#!/usr/bin/env python3
"""analyze_xor.py — stage-1 analysis for xor_probe_v2. numpy only (no scikit-learn, no pandas,
per explicit instruction). Reads one or more run directories (each run_dir/data.tsv + meta.json),
writes hash.json and summary.md into --outdir.

Usage: python3 analyze_xor.py --outdir ANALYSIS_DIR RUN_DIR [RUN_DIR ...]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

# Schema v2 (round 3): added smid_actual (L7). Schema v3 (round 4): added seq, the 0-based index
# of a sample within its launch's actual visiting order — needed by the off-by-one shift test
# (item 4), the cold-axis first-line-in-page check (item 3), and L8's position-vs-noise scoring.
# Neither change is backward-compatible with older files; load_run raises loudly rather than
# silently misparsing a column.
COLS = ["run_id", "axis", "gpu_uuid", "chunk", "window", "page4k", "line", "sm", "warm_sm",
        "rep", "load_level", "cycles", "ran", "smid_actual", "seq"]


def load_run(run_dir):
    tsv_path = os.path.join(run_dir, "data.tsv")
    meta_path = os.path.join(run_dir, "meta.json")
    rows = []
    with open(tsv_path, "r") as f:
        header = f.readline().rstrip("\n").split("\t")
        assert header == COLS, f"{tsv_path}: unexpected header {header}"
        for line in f:
            parts = line.rstrip("\n").split("\t")
            rows.append(parts)
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return rows, meta


def as_struct(rows):
    """Convert the raw string rows into a numpy structured array for fast filtering."""
    n = len(rows)
    dt = np.dtype([
        ("axis", "U32"), ("gpu_uuid", "U64"), ("chunk", "i4"), ("window", "i4"), ("page4k", "i4"),
        ("line", "i4"), ("sm", "i4"), ("warm_sm", "i4"), ("rep", "i4"), ("load_level", "i4"),
        ("cycles", "f8"), ("ran", "i4"), ("smid_actual", "i4"), ("seq", "i4"),
    ])
    arr = np.zeros(n, dtype=dt)
    for i, r in enumerate(rows):
        arr[i] = (r[1], r[2], int(r[3]), int(r[4]), int(r[5]), int(r[6]), int(r[7]), int(r[8]),
                  int(r[9]), int(r[10]), float(r[11]), int(r[12]), int(r[13]), int(r[14]))
    return arr


# ── L7: wrong-SM check ─────────────────────────────────────────────────────────
def check_l7_smid(arr):
    """Every `ran==1` row's smid_actual (read inside the kernel) must equal its own `sm` column
    (what the host asked for). Should be unreachable by construction (the pin+claim gate already
    filters on this inside the kernel), but the audit asks for the check to exist and fire on its
    own, not rely on that gate's logic being correct."""
    sub = arr[arr["ran"] == 1]
    if sub.size == 0:
        return {"checked": 0, "mismatches": 0, "rate": float("nan")}
    mism = int(np.sum(sub["smid_actual"] != sub["sm"]))
    return {"checked": int(sub.size), "mismatches": mism, "rate": mism / sub.size}


# ── L2 runtime half: GATE_FLOOR cross-check from the TSV itself ────────────────
def check_gate_floor(arr, floor_cyc=20.0):
    """No real memory access on H100 is under ~20 cycles. Cross-checks the binary's own
    track_floor()/GATE_FLOOR (printed in its LIES table) against the data that actually landed in
    the TSV — redundant by design: a discriminant that only exists in one place is one a future
    refactor can silently break."""
    sub = arr[arr["ran"] == 1]
    if sub.size == 0:
        return {"checked": 0, "below_floor": 0, "min_cycles": float("nan")}
    below = int(np.sum(sub["cycles"] < floor_cyc))
    return {"checked": int(sub.size), "below_floor": below, "min_cycles": float(sub["cycles"].min())}


# ── Step 1: 2-means / 2-component clustering (numpy only) ───────────────────
def two_means(x, iters=100):
    """1-D 2-means. Returns (lo, hi, labels) where labels[i] in {0,1}, 1 = high cluster."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), np.zeros(0, dtype=int)
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return lo, hi, np.zeros(x.size, dtype=int)
    labels = np.zeros(x.size, dtype=int)
    for _ in range(iters):
        labels = (np.abs(x - hi) < np.abs(x - lo)).astype(int)
        new_lo = x[labels == 0].mean() if np.any(labels == 0) else lo
        new_hi = x[labels == 1].mean() if np.any(labels == 1) else hi
        if abs(new_lo - lo) < 1e-9 and abs(new_hi - hi) < 1e-9:
            lo, hi = new_lo, new_hi
            break
        lo, hi = new_lo, new_hi
    return lo, hi, labels


def gmm_1d_two_component(x, iters=200):
    """Tiny 2-component 1-D Gaussian EM, numpy only. Returns dict with means, stds, weights,
    and per-sample component responsibility (soft label). Falls back to two_means init."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 4:
        lo, hi, lab = two_means(x)
        return {"mu": [lo, hi], "sigma": [1.0, 1.0], "w": [0.5, 0.5], "resp": lab.astype(float)}
    lo, hi, lab = two_means(x)
    mu = np.array([lo, hi], dtype=np.float64)
    sigma = np.array([max(1.0, x[lab == 0].std() if np.any(lab == 0) else 1.0),
                       max(1.0, x[lab == 1].std() if np.any(lab == 1) else 1.0)])
    w = np.array([0.5, 0.5])
    for _ in range(iters):
        # E-step
        p0 = w[0] * np.exp(-0.5 * ((x - mu[0]) / sigma[0]) ** 2) / (sigma[0] * np.sqrt(2 * np.pi))
        p1 = w[1] * np.exp(-0.5 * ((x - mu[1]) / sigma[1]) ** 2) / (sigma[1] * np.sqrt(2 * np.pi))
        denom = p0 + p1
        denom[denom == 0] = 1e-300
        r1 = p1 / denom
        r0 = 1 - r1
        # M-step
        n0, n1 = r0.sum(), r1.sum()
        if n0 < 1e-6 or n1 < 1e-6:
            break
        mu_new = np.array([(r0 * x).sum() / n0, (r1 * x).sum() / n1])
        sigma_new = np.array([
            max(1e-3, np.sqrt((r0 * (x - mu_new[0]) ** 2).sum() / n0)),
            max(1e-3, np.sqrt((r1 * (x - mu_new[1]) ** 2).sum() / n1)),
        ])
        w_new = np.array([n0 / x.size, n1 / x.size])
        if np.allclose(mu_new, mu, atol=1e-6) and np.allclose(sigma_new, sigma, atol=1e-6):
            mu, sigma, w = mu_new, sigma_new, w_new
            break
        mu, sigma, w = mu_new, sigma_new, w_new
    if mu[0] > mu[1]:
        mu, sigma, w = mu[::-1], sigma[::-1], w[::-1]
        r1 = 1 - r1
    return {"mu": mu.tolist(), "sigma": sigma.tolist(), "w": w.tolist(), "resp": r1}


def fit_axis_gmm(arr, axis):
    sub = arr[(arr["axis"] == axis) & (arr["ran"] == 1)]
    if sub.size == 0:
        return None
    fit = gmm_1d_two_component(sub["cycles"])
    gap = fit["mu"][1] - fit["mu"][0]
    resp = np.asarray(fit["resp"])
    sigma = fit["sigma"]
    mu = fit["mu"]
    z0 = np.abs(sub["cycles"] - mu[0]) / max(sigma[0], 1e-6)
    z1 = np.abs(sub["cycles"] - mu[1]) / max(sigma[1], 1e-6)
    neither = float(np.mean((z0 > 3) & (z1 > 3)))
    # Item 7: report raw vs 3-sigma-cleaned means side by side, never filtering silently. DGNA's
    # own text drops samples beyond mu_hi + 3*sigma_hi before reporting its remote-DRAM mean
    # (~759 raw -> ~728 cleaned); replicating exactly that rule here, as a SEPARATE reported
    # number, not a substitute for the raw gmm fit used everywhere else in this file.
    raw_mean = float(np.mean(sub["cycles"]))
    raw_std = float(np.std(sub["cycles"]))
    keep = sub["cycles"] <= mu[1] + 3 * max(sigma[1], 1e-6)
    cleaned_mean = float(np.mean(sub["cycles"][keep])) if np.any(keep) else float("nan")
    cleaned_frac_dropped = float(1.0 - np.mean(keep))
    return {"axis": axis, "n": int(sub.size), "mu_lo": mu[0], "mu_hi": mu[1], "gap": gap,
            "sigma_lo": sigma[0], "sigma_hi": sigma[1], "frac_neither_3sigma": neither,
            "raw_mean": raw_mean, "raw_std": raw_std,
            "cleaned_mean_mu_hi_plus_3sigma": cleaned_mean, "cleaned_frac_dropped": cleaned_frac_dropped,
            "labels": (resp > 0.5).astype(int), "rows": sub}


# ── Step 2: controls ──────────────────────────────────────────────────────────
def check_controls(arr, cached_cold_fit=None):
    """cached_cold_fit: optional pre-computed fit_axis_gmm(arr, "cold") result, so main() can
    compute it once and share it with per_page_sm_labels/cross_axis_checks. Defaults to None,
    which recomputes exactly as before."""
    out = {}
    flush = arr[(arr["axis"] == "ctrl_flush") & (arr["ran"] == 1)]
    if flush.size:
        # FIXED: classify against the `cold` axis's own fitted near/far centroids, not a fresh
        # 2-means forced onto ctrl_flush alone. ctrl_flush's values are (if the control is working)
        # unimodal — all misses — and a forced 2-way split of a unimodal sample always carves it
        # roughly in half regardless of where the values actually sit, which made this gate read
        # ~50% "failure" on data that was actually fine. Nearest-centroid classification against
        # cold's mu_lo/mu_hi is well-defined even for a unimodal control sample.
        cold_fit = cached_cold_fit if cached_cold_fit is not None else fit_axis_gmm(arr, "cold")
        if cold_fit:
            mu_lo, mu_hi = cold_fit["mu_lo"], cold_fit["mu_hi"]
            high_frac = float(np.mean(np.abs(flush["cycles"] - mu_hi) < np.abs(flush["cycles"] - mu_lo)))
        else:
            # no cold fit to classify against (e.g. this run only has ctrl_flush); fall back to the
            # old self-clustering, noisy on a unimodal sample but better than nothing.
            fit = fit_axis_gmm(arr, "ctrl_flush")
            high_frac = float(np.mean(fit["labels"])) if fit else float("nan")
        out["ctrl_flush_high_frac"] = high_frac
        out["ctrl_flush_fail_rate"] = 1.0 - high_frac if not np.isnan(high_frac) else float("nan")
    double = arr[(arr["axis"] == "ctrl_double") & (arr["ran"] == 1)]
    if double.size:
        # rows alternate first,second per (chunk,window,page4k,line,sm,rep) in file order
        firsts = double["cycles"][0::2]
        seconds = double["cycles"][1::2]
        n = min(firsts.size, seconds.size)
        out["ctrl_double_first_mean"] = float(firsts[:n].mean())
        out["ctrl_double_second_mean"] = float(seconds[:n].mean())
        out["ctrl_double_delta"] = float(firsts[:n].mean() - seconds[:n].mean())
    tlb = arr[(arr["axis"] == "ctrl_tlb") & (arr["ran"] == 1)]
    if tlb.size:
        # chunk == -2 tags the virgin (never-before-touched) line: a real cold-TLB first touch,
        # one per (sm, rep). Everything else is the normal, by-now TLB-warm ctrl_samples lines.
        # This replaced a file-order-inference convention that was wrong after run-global rep 0
        # (every later "first in file order" was actually already TLB-warm) — see xor_probe_v2.cu's
        # comment above pick_ctrl_lines.
        first_vals = tlb[tlb["chunk"] == -2]["cycles"]
        rest_vals = tlb[tlb["chunk"] != -2]["cycles"]
        if first_vals.size and rest_vals.size:
            out["ctrl_tlb_first_mean"] = float(first_vals.mean())
            out["ctrl_tlb_rest_mean"] = float(rest_vals.mean())
            out["ctrl_tlb_delta"] = float(first_vals.mean() - rest_vals.mean())
    return out


# ── Step 3: per-(page,sm) label + purity ──────────────────────────────────────
def per_page_sm_labels(arr, axis="cold", cached_fit=None):
    """cached_fit: optional pre-computed fit_axis_gmm(arr, axis) result — ONLY valid when the
    caller's `arr` here is identical to the array that fit was computed from. Defaults to None,
    which recomputes exactly as before; callers that pass a different array for `arr` (e.g.
    load_invariance's per-load subsets) must not pass a fit computed on a different array."""
    fit = cached_fit if cached_fit is not None else fit_axis_gmm(arr, axis)
    if fit is None:
        return None, None
    rows = fit["rows"]
    labels = fit["labels"]
    cells = defaultdict(list)
    for row, lab in zip(rows, labels):
        key = (int(row["chunk"]), int(row["window"]), int(row["page4k"]), int(row["sm"]))
        cells[key].append(lab)
    page_sm_label = {}
    purities = []
    for key, labs in cells.items():
        labs = np.asarray(labs)
        maj = int(np.round(labs.mean()))
        purity = float(np.mean(labs == maj))
        page_sm_label[key] = (maj, purity, len(labs))
        purities.append(purity)
    return page_sm_label, np.asarray(purities)


# ── Step 4: rank-1 GF(2) fit ───────────────────────────────────────────────────
def rank1_gf2_fit(page_sm_label):
    pages = sorted(set((c, w, p) for (c, w, p, sm) in page_sm_label.keys()))
    sms = sorted(set(sm for (c, w, p, sm) in page_sm_label.keys()))
    page_idx = {pg: i for i, pg in enumerate(pages)}
    sm_idx = {s: i for i, s in enumerate(sms)}
    M = np.full((len(pages), len(sms)), -1, dtype=int)
    for (c, w, p, sm), (maj, purity, n) in page_sm_label.items():
        M[page_idx[(c, w, p)], sm_idx[sm]] = maj
    home = M[:, sm_idx.get(sms[0], 0)].copy() if sms else np.zeros(len(pages), dtype=int)
    home[home < 0] = 0
    side = np.zeros(len(sms), dtype=int)
    for _ in range(20):
        for j in range(len(sms)):
            col = M[:, j]
            valid = col >= 0
            if not np.any(valid):
                continue
            pred_home = home[valid]
            xorv = col[valid] ^ pred_home
            side[j] = int(np.round(xorv.mean()))
        for i in range(len(pages)):
            row = M[i, :]
            valid = row >= 0
            if not np.any(valid):
                continue
            xorv = row[valid] ^ side[valid]
            home[i] = int(np.round(xorv.mean()))
    mism = 0
    total = 0
    mismatch_cells = []
    for (c, w, p, sm), (maj, purity, n) in page_sm_label.items():
        pred = home[page_idx[(c, w, p)]] ^ side[sm_idx[sm]]
        total += 1
        if pred != maj:
            mism += 1
            mismatch_cells.append((c, w, p, sm))
    mismatch_rate = mism / total if total else float("nan")
    rule_of_three_95 = 3.0 / total if (mism == 0 and total > 0) else None
    side0 = int(np.sum(side == 0))
    side1 = int(np.sum(side == 1))
    return {
        "home": {str(pg): int(h) for pg, h in zip(pages, home)},
        "side": {str(s): int(v) for s, v in zip(sms, side)},
        "mismatch_count": mism, "total_cells": total, "mismatch_rate": mismatch_rate,
        "rule_of_three_95_upper": rule_of_three_95,
        "side_sizes": {"0": side0, "1": side1},
        "mismatch_cells": mismatch_cells[:200],
    }


# ── Round 4: position/shift discriminants (items 3, 4, 8) ───────────────────────
# All three turned out to need the same underlying structure — a sample's position within its
# own launch's visiting order — which is why `seq` (schema v3) was added rather than inferring
# position from file order a third time (round 3's ctrl_tlb convention already showed that's
# fragile: see xor_probe_v2.cu's comment above pick_ctrl_lines).
def rank_by_page_position(arr, axis="cold"):
    """For each (sm, rep) launch, group this axis's samples by physical page, sort each page's
    group by `seq`, and return {rank: [cycles, ...]} where rank 0 = the line of that page visited
    earliest in that launch's actual order. Used by item 3 (TLB) and L8 (position-vs-noise)."""
    sub = arr[(arr["axis"] == axis) & (arr["ran"] == 1)]
    by_launch_page = defaultdict(list)
    for row in sub:
        key = (int(row["sm"]), int(row["rep"]), int(row["chunk"]), int(row["window"]), int(row["page4k"]))
        by_launch_page[key].append((int(row["seq"]), float(row["cycles"])))
    rank_cycles = defaultdict(list)
    for _, items in by_launch_page.items():
        items.sort(key=lambda t: t[0])
        for rank, (seq, cyc) in enumerate(items):
            rank_cycles[rank].append(cyc)
    return rank_cycles


def check_tlb_cold_axis(arr, threshold=30.0, rank_cycles=None):
    """Item 3: on the COLD axis itself (not the separate ctrl_tlb virgin-pool control), the first
    sampled line of a page within a launch should not differ from that page's other sampled lines
    by more than `threshold` cycles, once the ordering fixes are in place. A large delta here after
    the round-4 fixes would mean the TLB warm genuinely isn't working (L6) or the ordering fix
    didn't fully land (H1/H2 residue).
    rank_cycles: optional pre-computed rank_by_page_position(arr, "cold") result, so main() can
    compute it once and share it with check_l8_position_vs_noise instead of twice from scratch.
    Defaults to None, which recomputes exactly as before — existing callers are unaffected."""
    if rank_cycles is None:
        rank_cycles = rank_by_page_position(arr, "cold")
    if 0 not in rank_cycles or not rank_cycles[0]:
        return {"note": "no rank-0 (first-in-page) samples found"}
    rest = [c for r, vals in rank_cycles.items() if r != 0 for c in vals]
    if not rest:
        return {"note": "no rank>0 samples to compare against"}
    first_mean = float(np.mean(rank_cycles[0]))
    rest_mean = float(np.mean(rest))
    delta = abs(first_mean - rest_mean)
    return {"first_mean": first_mean, "rest_mean": rest_mean, "delta": delta,
            "threshold": threshold, "fail": delta >= threshold}


def check_l8_position_vs_noise(arr, axis="cold", max_rank=4, rank_cycles=None):
    """L8: per-position latency distribution within a page. Flags if position 0 differs from
    positions 1..max_rank-1 by more than ~3x the average within-position stdev (a crude but
    explicit noise bound, not eyeballing).
    rank_cycles: optional pre-computed rank_by_page_position(arr, axis) result; see
    check_tlb_cold_axis's docstring. Defaults to None (recomputes, unchanged behavior)."""
    if rank_cycles is None:
        rank_cycles = rank_by_page_position(arr, axis)
    means, stds = {}, {}
    for r in range(max_rank):
        if r in rank_cycles and rank_cycles[r]:
            means[r] = float(np.mean(rank_cycles[r]))
            stds[r] = float(np.std(rank_cycles[r]))
    if 0 not in means or len(means) < 2:
        return {"note": "insufficient per-position data"}
    others = [means[r] for r in means if r != 0]
    noise = float(np.mean(list(stds.values()))) if stds else 0.0
    diff = abs(means[0] - float(np.mean(others)))
    flag_threshold = max(3.0 * noise, 10.0)
    return {"position_means": means, "position0_vs_rest_diff": diff,
            "noise_estimate": noise, "flag_threshold": flag_threshold, "flag": diff > flag_threshold}


def build_label_with_shift(arr, axis, shift):
    """Item 4 (off-by-one shift test): rebuild per-(page,sm) labels, but pair each row's measured
    CYCLES value with the ADDRESS IDENTITY of the sample `shift` positions away in `seq` order
    within the same (sm,rep) launch (shift=0: normal; shift=-1: paired with the PREVIOUS row's
    address; shift=+1: with the NEXT row's). If a shifted pairing fits a cleaner rank-1 structure
    than the aligned one, the measured cycles are attached to the wrong sample — exactly the
    pattern CTRL_DOUBLE's inversion (first=17, second=812 on the real smoke run) predicts."""
    sub = arr[(arr["axis"] == axis) & (arr["ran"] == 1)]
    if sub.size == 0:
        return {}
    fit = gmm_1d_two_component(sub["cycles"])
    mu = fit["mu"]
    by_launch = defaultdict(list)
    for row in sub:
        by_launch[(int(row["sm"]), int(row["rep"]))].append(row)
    cells = defaultdict(list)
    for _, rows_list in by_launch.items():
        rows_list = sorted(rows_list, key=lambda r: int(r["seq"]))
        n = len(rows_list)
        for i, row in enumerate(rows_list):
            src_i = i + shift
            if src_i < 0 or src_i >= n:
                continue
            cyc = float(rows_list[src_i]["cycles"])
            lab = 1 if abs(cyc - mu[1]) < abs(cyc - mu[0]) else 0
            addr_key = (int(row["chunk"]), int(row["window"]), int(row["page4k"]), int(row["sm"]))
            cells[addr_key].append(lab)
    page_sm_label = {}
    for key, labs in cells.items():
        labs = np.asarray(labs)
        maj = int(np.round(labs.mean()))
        purity = float(np.mean(labs == maj))
        page_sm_label[key] = (maj, purity, len(labs))
    return page_sm_label


def check_shift_test(arr, axis="cold"):
    results = {}
    for shift in (-1, 0, 1):
        psl = build_label_with_shift(arr, axis, shift)
        if not psl:
            results[shift] = {"mismatch_rate": float("nan"), "total_cells": 0}
            continue
        r1 = rank1_gf2_fit(psl)
        results[shift] = {"mismatch_rate": r1["mismatch_rate"], "total_cells": r1["total_cells"]}
    aligned_rate = results[0]["mismatch_rate"]
    best_shift, best = min(results.items(), key=lambda kv: kv[1]["mismatch_rate"]
                            if not np.isnan(kv[1]["mismatch_rate"]) else float("inf"))
    shift_wins = (best_shift != 0 and not np.isnan(best["mismatch_rate"])
                  and not np.isnan(aligned_rate) and best["mismatch_rate"] < aligned_rate - 1e-9)
    return {
        "per_shift_mismatch_rate": {str(k): v["mismatch_rate"] for k, v in results.items()},
        "aligned_is_best": not shift_wins,
        "run_invalid_if_shift_wins": shift_wins,
    }


# ── Step 5: GF(2) hash fit with held-out prediction ───────────────────────────
def gf2_gauss_solve(X, y):
    """Solve X @ coef = y over GF(2) by Gaussian elimination. X: (n, d) {0,1}, y: (n,) {0,1}.
    Returns coef (d,) or None if inconsistent/underdetermined (returns best-effort via least
    squares in that case, since real data is noisy, not exact)."""
    n, d = X.shape
    A = np.concatenate([X.astype(np.uint8), y.reshape(-1, 1).astype(np.uint8)], axis=1).copy()
    row = 0
    pivot_cols = []
    for col in range(d):
        pivot = None
        for r in range(row, n):
            if A[r, col]:
                pivot = r
                break
        if pivot is None:
            continue
        A[[row, pivot]] = A[[pivot, row]]
        for r in range(n):
            if r != row and A[r, col]:
                A[r, :] ^= A[row, :]
        pivot_cols.append(col)
        row += 1
        if row == n:
            break
    coef = np.zeros(d, dtype=np.uint8)
    for i, col in enumerate(pivot_cols):
        coef[col] = A[i, d]
    return coef


def bits_for_page(chunk, window, page4k, n_chunks):
    """VA bits 12..20 (9 bits) within the 2 MiB chunk, as a feature vector, plus a one-hot
    chunk constant for the per-chunk unknown bits >=21. offset_within_chunk computed from
    window/page4k assuming WINDOW_BYTES=64KiB, PAGE_BYTES=4KiB (matches xor_probe_v2.cu)."""
    offset = window * 65536 + page4k * 4096
    bits = [(offset >> b) & 1 for b in range(12, 21)]
    onehot = [0] * n_chunks
    onehot[chunk] = 1
    return np.array(bits + onehot, dtype=np.uint8)


def hash_fit(page_sm_label, home, seed=12345):
    pages = sorted(set((c, w, p) for (c, w, p) in (k[:3] for k in page_sm_label.keys())))
    n_chunks = max(c for c, w, p in pages) + 1
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(pages))
    half = len(pages) // 2
    train_idx, test_idx = idx[:half], idx[half:]

    def build(indices):
        X = np.stack([bits_for_page(*pages[i], n_chunks) for i in indices])
        y = np.array([home[str(pages[i])] for i in indices], dtype=np.uint8)
        return X, y

    Xtr, ytr = build(train_idx)
    Xte, yte = build(test_idx)
    coef = gf2_gauss_solve(Xtr, ytr)
    pred_tr = (Xtr @ coef) % 2
    pred_te = (Xte @ coef) % 2
    acc_tr = float(np.mean(pred_tr == ytr))
    acc_te = float(np.mean(pred_te == yte))

    # DGNA formula: ID = floor((x+1-H(x>=8))/2) mod 2, x = offset/4096 mod 16
    def dgna(pg):
        c, w, p = pg
        x = p % 16
        return ((x + 1 - (1 if x >= 8 else 0)) // 2) % 2

    def b12_xor_b13(pg):
        c, w, p = pg
        offset = w * 65536 + p * 4096
        return ((offset >> 12) & 1) ^ ((offset >> 13) & 1)

    # L12: DGNA's own stated nonlinear form, b13 ^ (b12 & ~b15), computed directly from address
    # bits rather than through the x-based formula above. The two SHOULD be algebraically
    # equivalent (per the task spec that introduced this probe), but computing both independently
    # and comparing them is itself a check on that claimed equivalence, not an assumption of it.
    def dgna_nonlinear(pg):
        c, w, p = pg
        offset = w * 65536 + p * 4096
        b12 = (offset >> 12) & 1
        b13 = (offset >> 13) & 1
        b15 = (offset >> 15) & 1
        return b13 ^ (b12 & (1 - b15))

    dgna_acc = float(np.mean([dgna(pages[i]) == home[str(pages[i])] for i in test_idx]))
    simple_acc = float(np.mean([b12_xor_b13(pages[i]) == home[str(pages[i])] for i in test_idx]))
    nonlinear_acc = float(np.mean([dgna_nonlinear(pages[i]) == home[str(pages[i])] for i in test_idx]))
    forms_agree = all(dgna(pg) == dgna_nonlinear(pg) for pg in pages)

    discriminating_x = [9, 11, 13, 15]
    disc_idx = [i for i in test_idx if (pages[i][2] % 16) in discriminating_x]
    dgna_disc_acc = (float(np.mean([dgna(pages[i]) == home[str(pages[i])] for i in disc_idx]))
                      if disc_idx else float("nan"))
    simple_disc_acc = (float(np.mean([b12_xor_b13(pages[i]) == home[str(pages[i])] for i in disc_idx]))
                        if disc_idx else float("nan"))
    nonlinear_disc_acc = (float(np.mean([dgna_nonlinear(pages[i]) == home[str(pages[i])] for i in disc_idx]))
                           if disc_idx else float("nan"))

    bit_names = [f"b{12+i}" for i in range(9)] + [f"chunk{c}" for c in range(n_chunks)]
    coeffs = {name: int(v) for name, v in zip(bit_names, coef)}
    return {
        "coefficients": coeffs,
        "train_accuracy": acc_tr, "test_accuracy": acc_te,
        "b14_nonzero": bool(coef[2]), "b15_nonzero": bool(coef[3]),
        "dgna_formula_test_accuracy": dgna_acc, "b12_xor_b13_test_accuracy": simple_acc,
        "dgna_nonlinear_test_accuracy": nonlinear_acc,
        "dgna_x_form_and_nonlinear_form_agree_on_all_pages": forms_agree,
        "dgna_formula_discriminating_accuracy": dgna_disc_acc,
        "b12_xor_b13_discriminating_accuracy": simple_disc_acc,
        "dgna_nonlinear_discriminating_accuracy": nonlinear_disc_acc,
        "overfitting_check": "held-out (test) accuracy reported above is never derived from the "
                              "training half; a hash is only worth reporting if test_accuracy is "
                              "not far below train_accuracy (gap = train - test, shown separately)",
        "train_minus_test_gap": acc_tr - acc_te,
        "n_train": len(train_idx), "n_test": len(test_idx), "seed": seed,
    }


# ── §4 negative control: CTRL_SAME_SIDE ─────────────────────────────────────────
def ctrl_same_side(arr, rank1, max_pairs=20):
    """Two SMs the pipeline itself classifies as the SAME side, same pages: the local/remote gap
    between them must be ~0. A pipeline that manufactures a gap here — on a pair it already
    believes are on the same side — is fitting noise, not the hash. Not a control that always
    passes by construction: it uses the SAME cold data and the SAME rank-1 fit as everything else,
    so a bug in either would show up here too."""
    side = {int(k): v for k, v in rank1["side"].items()}
    by_side = {0: [], 1: []}
    for sm, s in side.items():
        by_side.get(s, []).append(sm)
    cold = arr[(arr["axis"] == "cold") & (arr["ran"] == 1)]
    gaps = []
    checked_pairs = 0
    for s in (0, 1):
        sms = by_side[s]
        for i in range(len(sms)):
            for j in range(i + 1, len(sms)):
                if checked_pairs >= max_pairs:
                    break
                a, b = sms[i], sms[j]
                ca = cold[cold["sm"] == a]
                cb = cold[cold["sm"] == b]
                if ca.size == 0 or cb.size == 0:
                    continue
                gap = abs(float(ca["cycles"].mean()) - float(cb["cycles"].mean()))
                gaps.append(gap)
                checked_pairs += 1
            if checked_pairs >= max_pairs:
                break
    if not gaps:
        return {"checked_pairs": 0, "note": "no same-side SM pairs with cold data to check"}
    return {"checked_pairs": len(gaps), "max_gap": float(np.max(gaps)), "mean_gap": float(np.mean(gaps)),
            "fail_threshold_cyc": 50.0, "any_pair_over_threshold": bool(np.max(gaps) > 50.0)}


# ── Step 6: cross-axis checks ─────────────────────────────────────────────────
def write_sm_side_tsv(outdir, page_sm_label, rank1):
    """sm, side, purity (mean per-cell purity over that SM's pages). One row per SM."""
    sm_cells = defaultdict(list)
    for (c, w, p, sm), (maj, purity, n) in page_sm_label.items():
        sm_cells[sm].append(purity)
    path = os.path.join(outdir, "sm_side.tsv")
    with open(path, "w") as f:
        f.write("sm\tside\tpurity\n")
        for sm in sorted(sm_cells.keys()):
            side = rank1["side"].get(str(sm))
            if side is None:
                continue
            purity = float(np.mean(sm_cells[sm]))
            f.write(f"{sm}\t{side}\t{purity:.4f}\n")
    return path


def load_sm_side_tsv(path):
    out = {}
    with open(path) as f:
        header = f.readline()
        assert header.rstrip("\n").split("\t") == ["sm", "side", "purity"], f"{path}: unexpected header"
        for line in f:
            sm, side, purity = line.rstrip("\n").split("\t")
            out[int(sm)] = {"side": int(side), "purity": float(purity)}
    return out


def compare_side_maps(old_path, rank1):
    """Per-SM disagreements between an earlier sm_side.tsv and this run's rank1 side map.
    The static SM<->side map should not change run to run; any disagreement is reported, never
    silently resolved, since it could mean the physical placement changed (different process) or
    the earlier map was from a different GPU."""
    old = load_sm_side_tsv(old_path)
    cur = {int(sm): v for sm, v in rank1["side"].items()}
    common = sorted(set(old.keys()) & set(cur.keys()))
    disagreements = [sm for sm in common if old[sm]["side"] != cur[sm]]
    return {
        "old_path": old_path, "n_common_sms": len(common),
        "n_disagreements": len(disagreements), "disagreement_rate": (len(disagreements) / len(common)) if common else float("nan"),
        "disagreeing_sms": disagreements,
    }


def cross_axis_checks(arr, page_sm_label, rank1, cached_cold_fit=None):
    """cached_cold_fit: optional pre-computed fit_axis_gmm(arr, "cold") result, used by the
    atomic-vs-cold block below. Defaults to None, which recomputes exactly as before."""
    out = {}
    home = rank1["home"]
    side = rank1["side"]
    twosm = arr[(arr["axis"] == "twosm") & (arr["ran"] == 1)]
    if twosm.size:
        # replication prediction: far L2 hit iff warmer is on page's home side and reader is not
        correct = 0
        total = 0
        for row in twosm:
            key3 = str((int(row["chunk"]), int(row["window"]), int(row["page4k"])))
            if key3 not in home:
                continue
            h = home[key3]
            sm_side = side.get(str(int(row["sm"])))
            warm_side = side.get(str(int(row["warm_sm"])))
            if sm_side is None or warm_side is None:
                continue
            predicted_far = (warm_side == h) and (sm_side != h)
            # classify this row via its own axis GMM membership computed earlier would need a full
            # refit; approximate using a fixed-population two_means on the twosm axis as a whole.
            total += 1
            out.setdefault("_twosm_rows", []).append((row["cycles"], predicted_far))
        if out.get("_twosm_rows"):
            cycles = np.array([c for c, _ in out["_twosm_rows"]])
            pred = np.array([p for _, p in out["_twosm_rows"]])
            _, _, labels = two_means(cycles)
            match = np.mean(labels == pred.astype(int))
            out["twosm_replication_match"] = float(match)
            del out["_twosm_rows"]
    atomic = arr[(arr["axis"] == "atomic") & (arr["ran"] == 1)]
    if atomic.size and page_sm_label:
        cold_fit = cached_cold_fit if cached_cold_fit is not None else fit_axis_gmm(arr, "cold")
        if cold_fit:
            _, _, atomic_labels = two_means(atomic["cycles"])
            cold_rows = cold_fit["rows"]
            cold_lab_by_key = {}
            for row, lab in zip(cold_rows, cold_fit["labels"]):
                key = (int(row["chunk"]), int(row["window"]), int(row["page4k"]), int(row["sm"]))
                cold_lab_by_key.setdefault(key, []).append(lab)
            match, total = 0, 0
            for row, lab in zip(atomic, atomic_labels):
                key = (int(row["chunk"]), int(row["window"]), int(row["page4k"]), int(row["sm"]))
                if key in cold_lab_by_key:
                    total += 1
                    if int(np.round(np.mean(cold_lab_by_key[key]))) == lab:
                        match += 1
            out["atomic_vs_cold_match"] = match / total if total else float("nan")
    chase = arr[(arr["axis"] == "chase") & (arr["ran"] == 1)]
    if chase.size:
        by_hops = defaultdict(list)
        for row in chase:
            by_hops[int(row["line"])].append(row["cycles"])  # chase stores hops in `line` (documented overload)
        curve = {h: float(np.median(v)) for h, v in sorted(by_hops.items())}
        out["chase_dilution_curve_cyc_per_hop"] = curve
    return out


# ── Step 7/8: load invariance, cross-run stability ────────────────────────────
def load_invariance(arr, page_sm_label_by_load):
    out = {}
    loads = sorted(page_sm_label_by_load.keys())
    if 0 not in loads:
        return out
    base = page_sm_label_by_load[0]
    for load in loads:
        if load == 0:
            continue
        other = page_sm_label_by_load[load]
        common = set(base.keys()) & set(other.keys())
        if not common:
            continue
        mism = sum(1 for k in common if base[k][0] != other[k][0])
        out[f"mismatch_rate_load_{load}_vs_0"] = mism / len(common)
    return out


def degeneracy_check(arr):
    """Any axis whose 'ran' cycle values have stdev < 5 or median < 100 almost certainly has its
    loads DCE'd (or some other measurement failure) rather than measuring real latency — the same
    failure mode the cluster SASS run caught in xor_probe_v2.cu before this fix. Checked per axis
    present in the data; any hit blocks every acceptance gate below, not just that axis's own."""
    bad = []
    for ax in sorted(set(str(a) for a in arr["axis"])):
        sub = arr[(arr["axis"] == ax) & (arr["ran"] == 1)]
        if sub.size == 0:
            continue
        std = float(np.std(sub["cycles"]))
        med = float(np.median(sub["cycles"]))
        if std < 5 or med < 100:
            bad.append({"axis": ax, "std": std, "median": med, "n": int(sub.size)})
    return bad


def cross_run_stability(hash_results):
    if len(hash_results) < 2:
        return {"note": "fewer than 2 runs; stability not assessed"}
    coeff_sets = [json.dumps(h["coefficients"], sort_keys=True) for h in hash_results]
    identical = len(set(coeff_sets)) == 1
    return {"identical_across_runs": identical, "n_runs": len(hash_results)}


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--compare-side", default=None,
                    help="path to an earlier sm_side.tsv; report per-SM disagreements with this run's side map")
    ap.add_argument("run_dirs", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    all_arrs = []
    metas = []
    for rd in args.run_dirs:
        rows, meta = load_run(rd)
        all_arrs.append(as_struct(rows))
        metas.append(meta)
    arr = np.concatenate(all_arrs) if len(all_arrs) > 1 else all_arrs[0]

    report = {"n_runs": len(args.run_dirs), "run_dirs": args.run_dirs}
    report["degenerate_axes"] = degeneracy_check(arr)
    report["l7_smid"] = check_l7_smid(arr)
    report["gate_floor"] = check_gate_floor(arr)
    # Computed once, shared by both checks below (previously each called rank_by_page_position
    # independently, recomputing the identical grouping over the full cold axis twice).
    cold_rank_cycles = rank_by_page_position(arr, "cold")
    report["tlb_cold_axis"] = check_tlb_cold_axis(arr, rank_cycles=cold_rank_cycles)
    report["l8_position"] = check_l8_position_vs_noise(arr, rank_cycles=cold_rank_cycles)
    report["shift_test"] = check_shift_test(arr)

    gmm = {}
    for axis in ("cold", "twosm", "atomic", "atomic_cold", "chase"):
        fit = fit_axis_gmm(arr, axis)
        if fit:
            gmm[axis] = {k: v for k, v in fit.items() if k not in ("labels", "rows")}
            if axis in ("cold", "twosm") and fit["gap"] < 100:
                gmm[axis]["FLAG"] = "gap < 100 cyc: wrong quantity being measured"
    report["gmm"] = gmm

    # Computed once, shared by check_controls / per_page_sm_labels's main call / cross_axis_checks
    # below (previously each recomputed fit_axis_gmm(arr, "cold") from scratch independently).
    # NOT reused inside load_invariance's loop further down: that loop calls per_page_sm_labels on
    # a per-load-filtered subset, not `arr`, so it needs its own fit on its own data (see the
    # purity-audit note in per_page_sm_labels's docstring) — substituting this cache there would
    # silently change load_invariance's result.
    cold_fit_cached = fit_axis_gmm(arr, "cold")
    report["controls"] = check_controls(arr, cached_cold_fit=cold_fit_cached)

    page_sm_label, purities = per_page_sm_labels(arr, "cold", cached_fit=cold_fit_cached)
    report["purity"] = {}
    if purities is not None and purities.size:
        report["purity"] = {
            "mean": float(purities.mean()), "min": float(purities.min()),
            "frac_below_0.9": float(np.mean(purities < 0.9)),
        }

    rank1 = rank1_gf2_fit(page_sm_label) if page_sm_label else None
    if rank1:
        report["rank1_gf2"] = {k: v for k, v in rank1.items() if k not in ("mismatch_cells",)}
        report["rank1_gf2"]["mismatch_cells_sample"] = rank1["mismatch_cells"][:20]
        sm_side_path = write_sm_side_tsv(args.outdir, page_sm_label, rank1)
        report["sm_side_tsv"] = sm_side_path
        if args.compare_side:
            report["side_comparison"] = compare_side_maps(args.compare_side, rank1)

    hash_report = None
    if rank1:
        hash_report = hash_fit(page_sm_label, rank1["home"])
        report["hash_fit"] = hash_report
        with open(os.path.join(args.outdir, "hash.json"), "w") as f:
            json.dump({"coefficients": hash_report["coefficients"],
                       "feature_order": list(hash_report["coefficients"].keys()),
                       "note": "coef over [b12..b20, chunk-one-hot]; VA offset within a 2 MiB chunk"},
                      f, indent=2)

    if rank1:
        report["cross_axis"] = cross_axis_checks(arr, page_sm_label, rank1, cached_cold_fit=cold_fit_cached)
        report["ctrl_same_side"] = ctrl_same_side(arr, rank1)

    loads = sorted(set(int(x) for x in arr["load_level"]))
    page_sm_by_load = {}
    for load in loads:
        sub = arr[arr["load_level"] == load]
        psl, _ = per_page_sm_labels(sub, "cold")
        if psl:
            page_sm_by_load[load] = psl
    report["load_invariance"] = load_invariance(arr, page_sm_by_load)

    report["cross_run_stability"] = cross_run_stability([hash_report] if hash_report else [])

    write_summary(args.outdir, report)
    with open(os.path.join(args.outdir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"wrote {args.outdir}/summary.md, {args.outdir}/report.json" +
          (f", {args.outdir}/hash.json" if rank1 else ""))


def write_summary(outdir, r):
    lines = ["# xor_probe_v2 stage-1 summary\n"]
    lines.append(f"Runs analyzed: {r['n_runs']}\n")
    lines.append("## Per-axis GMM fit\n")
    lines.append("| axis | n | mu_lo | mu_hi | gap | frac_neither_3sigma | raw_mean/std | cleaned_mean (mu_hi+3sig) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for axis, g in r.get("gmm", {}).items():
        flag = f" **{g['FLAG']}**" if "FLAG" in g else ""
        lines.append(f"| {axis} | {g['n']} | {g['mu_lo']:.1f} | {g['mu_hi']:.1f} | {g['gap']:.1f} | "
                      f"{g['frac_neither_3sigma']:.3f}{flag} | {g['raw_mean']:.1f}/{g['raw_std']:.1f} | "
                      f"{g['cleaned_mean_mu_hi_plus_3sigma']:.1f} ({g['cleaned_frac_dropped']*100:.2f}% dropped) |")
    lines.append("\nItem 7: raw and 3-sigma-cleaned means are reported side by side above, per axis. "
                 "Nothing in this file silently drops samples before computing mu_lo/mu_hi/gap — the "
                 "cleaned column is informational, matching DGNA's own stated cleaning rule, not a "
                 "substitute for the raw fit everything else here is computed from.")
    lines.append("\n## Controls\n")
    for k, v in r.get("controls", {}).items():
        lines.append(f"- {k}: {v}")
    l7_info = r.get("l7_smid", {})
    if l7_info.get("checked", 0) > 0:
        lines.append(f"- L7 GATE_SMID: {l7_info['mismatches']}/{l7_info['checked']} mismatches "
                     f"(rate={l7_info['rate']:.2e})")
    gf_info = r.get("gate_floor", {})
    if gf_info.get("checked", 0) > 0:
        lines.append(f"- L2 GATE_FLOOR: min cycles={gf_info['min_cycles']:.1f}, "
                     f"{gf_info['below_floor']}/{gf_info['checked']} rows below 20 cyc")
    if "sm_side_tsv" in r:
        lines.append(f"\n## SM/side map\n\nWritten to `{r['sm_side_tsv']}`.")
        rank1 = r.get("rank1_gf2", {})
        if "side_sizes" in rank1:
            lines.append(f"Side sizes: {rank1['side_sizes']}")
    if "side_comparison" in r:
        sc = r["side_comparison"]
        lines.append(f"\n## Side-map stability vs `{sc['old_path']}`\n")
        lines.append(f"- {sc['n_common_sms']} SMs in common, {sc['n_disagreements']} disagree "
                     f"(rate={sc['disagreement_rate']:.4f})")
        if sc["disagreeing_sms"]:
            lines.append(f"- disagreeing SMs: {sc['disagreeing_sms']}")
    lines.append("\n## Acceptance criteria\n")

    l7 = r.get("l7_smid", {})
    l7_fail = l7.get("checked", 0) > 0 and l7.get("mismatches", 0) > 0
    gf = r.get("gate_floor", {})
    gf_fail = gf.get("checked", 0) > 0 and gf.get("below_floor", 0) > 0
    degenerate = r.get("degenerate_axes", [])
    shift = r.get("shift_test", {})
    shift_fail = shift.get("run_invalid_if_shift_wins", False)

    if degenerate or l7_fail or gf_fail or shift_fail:
        if degenerate:
            lines.append("**DEGENERATE: loads likely DCE'd.** The following axes have cycle stdev < 5 "
                         "or median < 100, which is not a plausible latency distribution:")
            for d in degenerate:
                lines.append(f"  - axis `{d['axis']}`: n={d['n']}, median={d['median']:.1f}, std={d['std']:.1f}")
        if l7_fail:
            lines.append(f"**L7 GATE_SMID FAIL**: {l7['mismatches']}/{l7['checked']} rows have "
                         f"smid_actual != sm — the kernel ran on a different SM than the one it was "
                         f"pinned to. This should be impossible by construction; investigate the "
                         f"pin+claim gate before trusting anything else in this run.")
        if gf_fail:
            lines.append(f"**L2/GATE_FLOOR FAIL**: {gf['below_floor']}/{gf['checked']} `ran` rows have "
                         f"cycles < 20 (min={gf['min_cycles']:.1f}) — no real H100 memory access is "
                         f"that fast. The timer is still reading before the load's value returns.")
        if shift_fail:
            lines.append(f"**ITEM 4 SHIFT TEST FAIL**: a shifted pairing fits a cleaner rank-1 "
                         f"structure than the aligned one (per-shift mismatch rates: "
                         f"{shift['per_shift_mismatch_rate']}) — the measured cycles are attached to "
                         f"the wrong sample (an off-by-one timing shift), exactly what CTRL_DOUBLE's "
                         f"pre-sweep gate is designed to catch before the sweep even starts.")
        lines.append("\nAll acceptance gates below are BLOCKED until this is fixed. This means the "
                     "measurement, not the hardware, produced this data — do not read gap, mismatch "
                     "rate, or accuracy numbers from a run flagged here.")
    else:
        # ITEM 5: A1 range gate, replacing the old ">= 140 cyc" one-sided threshold. The round-4
        # smoke run reported gap=451.2 cyc, which PASSED the old gate and was still non-physical —
        # a gap that large on H100's DGNA-reported scale means two broken measurements are being
        # averaged together, not a wide-but-real local/remote split. All three bounds must hold.
        gmm = r.get("gmm", {})
        cold = gmm.get("cold", {})
        mu_lo, mu_hi, cold_gap = cold.get("mu_lo", float("nan")), cold.get("mu_hi", float("nan")), cold.get("gap", float("nan"))
        a1_checks = {
            "mu_lo in [500,680]": not np.isnan(mu_lo) and 500 <= mu_lo <= 680,
            "mu_hi in [650,820]": not np.isnan(mu_hi) and 650 <= mu_hi <= 820,
            "gap in [130,250]": not np.isnan(cold_gap) and 130 <= cold_gap <= 250,
        }
        a1_pass = all(a1_checks.values())
        a1 = "PASS" if a1_pass else "FAIL"
        if np.isnan(cold_gap):
            lines.append("- A1: no cold data (FAIL — treated as not met)")
        else:
            lines.append(f"- A1 (mu_lo in [500,680], mu_hi in [650,820], gap in [130,250]): {a1} "
                         f"(mu_lo={mu_lo:.1f}, mu_hi={mu_hi:.1f}, gap={cold_gap:.1f})")
            if not a1_pass:
                failed = [k for k, v in a1_checks.items() if not v]
                lines.append(f"  - failed: {failed}")

        ctrl = r.get("controls", {})
        flush_fail = ctrl.get("ctrl_flush_fail_rate", float("nan"))
        gate_open = a1_pass and (not np.isnan(flush_fail)) and flush_fail < 0.05
        if not gate_open:
            why = []
            if not a1_pass:
                why.append("A1 did not pass")
            if np.isnan(flush_fail):
                why.append("no ctrl_flush data")
            elif flush_fail >= 0.05:
                why.append(f"ctrl_flush_fail_rate={flush_fail:.4f} >= 0.05")
            lines.append(f"- A2/A3: BLOCKED ({'; '.join(why)})")
        else:
            rank1 = r.get("rank1_gf2")
            if rank1:
                s0, s1 = rank1["side_sizes"]["0"], rank1["side_sizes"]["1"]
                expected_half = (s0 + s1) / 2.0
                sides_ok = abs(s0 - expected_half) <= 2 and abs(s1 - expected_half) <= 2
                a2_pass = sides_ok and rank1["mismatch_rate"] <= 1e-3
                a2 = "PASS" if a2_pass else "FAIL"
                lines.append(f"- A2 (rank-1 mismatch <= 1e-3, both sides within +-2 of total/2): "
                             f"{a2} (rate={rank1['mismatch_rate']:.5f}, sides={s0}/{s1}, "
                             f"expected~{expected_half:.0f})")
            hf = r.get("hash_fit")
            if hf:
                a3 = "PASS" if hf["test_accuracy"] >= 0.995 else "FAIL"
                lines.append(f"- A3 (held-out hash accuracy >= 99.5%): {a3} (acc={hf['test_accuracy']:.4f}, "
                             f"train-test gap={hf['train_minus_test_gap']:.4f})")
                lines.append(f"  - b14 nonzero: {hf['b14_nonzero']}, b15 nonzero: {hf['b15_nonzero']}")
                lines.append(f"  - DGNA (x-form) test accuracy: {hf['dgna_formula_test_accuracy']:.4f}")
                lines.append(f"  - DGNA nonlinear (b13^(b12&~b15)) test accuracy: {hf['dgna_nonlinear_test_accuracy']:.4f}"
                             f" — agrees with x-form on all pages: {hf['dgna_x_form_and_nonlinear_form_agree_on_all_pages']}")
                lines.append(f"  - b12^b13 (linear) test accuracy: {hf['b12_xor_b13_test_accuracy']:.4f}")

        sss = r.get("ctrl_same_side", {})
        if sss.get("checked_pairs", 0) > 0:
            sss_fail = sss.get("any_pair_over_threshold", False)
            lines.append(f"- CTRL_SAME_SIDE (negative control; same-side SM pairs' gap should be ~0): "
                         f"{'FAIL' if sss_fail else 'PASS'} (max_gap={sss['max_gap']:.1f} cyc over "
                         f"{sss['checked_pairs']} pairs, threshold=50 cyc)")

        ca = r.get("cross_axis", {})
        if "twosm_replication_match" in ca:
            a4 = "PASS" if ca["twosm_replication_match"] >= 0.99 else "FAIL"
            lines.append(f"- A4 (twosm matches replication prediction >= 99%): {a4} "
                         f"({ca['twosm_replication_match']:.4f})")
        li = r.get("load_invariance", {})
        if li:
            worst = max(li.values()) if li else float("nan")
            a5 = "PASS" if worst <= 1e-3 else "FAIL"
            lines.append(f"- A5 (cold labels stable across load, mismatch <= 1e-3): {a5} (worst={worst:.5f})")
        if "chase_dilution_curve_cyc_per_hop" in ca:
            lines.append(f"- A6 (chase dilution curve): {ca['chase_dilution_curve_cyc_per_hop']} "
                         f"(not auto-scored against +-30%% of 175*misses/hops here; inspect by eye)")

        tlb_ca = r.get("tlb_cold_axis", {})
        if "delta" in tlb_ca:
            tlb_fail = tlb_ca["fail"]
            lines.append(f"- ITEM 3 CTRL_TLB (cold axis, first-line-in-page vs rest): "
                         f"{'FAIL' if tlb_fail else 'PASS'} (first_mean={tlb_ca['first_mean']:.1f}, "
                         f"rest_mean={tlb_ca['rest_mean']:.1f}, delta={tlb_ca['delta']:.1f}, "
                         f"threshold={tlb_ca['threshold']:.0f})")
        l8 = r.get("l8_position", {})
        if "position0_vs_rest_diff" in l8:
            lines.append(f"- L8 position-vs-noise: {'FLAG' if l8['flag'] else 'ok'} "
                         f"(position0_vs_rest_diff={l8['position0_vs_rest_diff']:.1f}, "
                         f"noise_estimate={l8['noise_estimate']:.1f}, "
                         f"means={l8['position_means']})")
        shift_report = r.get("shift_test", {})
        if shift_report:
            lines.append(f"- ITEM 4 shift test: {'INVALID — see above' if shift_report.get('run_invalid_if_shift_wins') else 'aligned (shift=0) is best'} "
                         f"(per-shift mismatch rates: {shift_report.get('per_shift_mismatch_rate')})")

    lines.append("\n## Not shown here\n")
    lines.append("- Stage 2 axes (fabric, contend, evict, bw, write): not run, not analyzed.")
    lines.append("- Any run whose controls failed is NOT auto-excluded above; check the Controls "
                "section and re-run report.json filtering by hand if a control looks wrong.")
    lines.append("- Anything not explicitly marked PASS/FAIL above is reported as data only, per the "
                "task's 'consistent with, never verified' rule for weaker evidence.")
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
