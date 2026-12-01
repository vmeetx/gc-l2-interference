#!/usr/bin/env python3
"""master_triage.py -- items 2-8 of the round-2 W50 placement-labeler offline triage.

Read-only. Imports analyze_curve.py (the existing, already-audited analyzer) for thr_far
resolution and the logistic fit, so this script does not re-derive that logic -- it reuses it,
the same way make_warm_delta_tsv.py does. numpy only; no scipy/pandas. Manual implementations of
Mann-Whitney U and Fisher's exact test (2x2), matching the no-scipy discipline used throughout
this project (tail_study.py's two-proportion z-test).

Run:  python master_triage.py
Reads: results/h100_verify/cluster_pull_20261018/curve_gpu*_s*.csv and the matching
       rev17_gpu*_s*.log files in the same directory. Writes nothing; prints the report.
"""
import glob
import itertools
import os
import re
import sys
from math import comb

import numpy as np

# FIX (2026-10-27 repo restructure): analyze_curve.py now lives in tools/h100_verify/ (it's a
# tool, not harness source); the old-runs cluster pull now lives under results/ (it's research
# output, not raw/private data). Previously both were under interference/formal/h100_verify.
# 2026-11-03: repo-relative (tools/ is now analysis/), so a fresh clone runs from any path.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOOLS_H100_VERIFY = os.path.join(REPO, "analysis", "h100_verify")
DATA_DIR = os.path.join(REPO, "results", "h100_verify", "cluster_pull_20261018")
sys.path.insert(0, TOOLS_H100_VERIFY)
import analyze_curve as ac  # noqa: E402

GROUP_THRESHOLD_CYC = 405  # from make_warm_delta_tsv.py / the existing warm_delta_by_run.tsv


# ---------- loading ----------

def parse_log_fields(log_path):
    """warm_delta_cyc, warm_solo_p50, hbm_lat (from the log's own latency-reference line)."""
    text = open(log_path, encoding="utf-8", errors="replace").read()
    out = {}
    m = re.search(r"warm_delta = (-?\d+)", text)
    out["warm_delta"] = int(m.group(1)) if m else None
    m = re.search(r"warm_solo p50 = (\d+)", text)
    out["warm_solo"] = int(m.group(1)) if m else None
    m = re.search(r"warm_coex p50\s*=\s*(\d+)", text)
    out["warm_coex"] = int(m.group(1)) if m else None
    m = re.search(r"latency reference.*?l2_lat=([\d.]+)\s*cyc\s*hbm_lat=([\d.]+)\s*cyc", text)
    out["log_l2_lat"] = float(m.group(1)) if m else None
    out["log_hbm_lat"] = float(m.group(2)) if m else None
    return out


def load_run(csv_path):
    name = os.path.basename(csv_path)
    if os.path.getsize(csv_path) == 0:
        return {"name": name, "empty": True}
    meta, pts, clocks = ac.load(csv_path)
    floor_arrs = [v for k, v in pts.items() if k[0] == "floor"]
    floor_lat = floor_arrs[0]
    sizes = sorted(mb for (lab, mb) in pts if lab == "coarse")
    coarse = {mb: pts[("coarse", mb)] for mb in sizes}
    x = np.asarray(sizes, dtype=float)
    thr, cents, thr_src = ac.resolve_thresholds(meta, floor_lat, None)

    row = {"name": name, "empty": False, "sizes": x, "coarse": coarse, "floor": floor_lat,
           "l2_lat": meta["l2_lat"], "hbm_lat": meta["hbm_lat"], "thr_mid": thr["thr_mid"],
           "thr_far": thr["thr_far"]}

    for label, t in (("mid", thr["thr_mid"]), ("far", thr["thr_far"])):
        norm, fl, plat, raw = ac.normalised(sizes, coarse, floor_lat, t)
        row[f"floor_rate_{label}"] = fl
        row[f"max_rate_{label}"] = plat
        row[f"raw_{label}"] = raw
        row[f"norm_{label}"] = norm
        if norm is not None:
            w50 = ac.fit_one(x, norm, ac.GD_FINAL)[0]
            row[f"w50_{label}"] = w50
        else:
            row[f"w50_{label}"] = float("nan")

    def interp_w50_linear(raw):
        for i in range(len(x) - 1):
            if raw[i] < 0.5 <= raw[i + 1]:
                return x[i] + (0.5 - raw[i]) * (x[i + 1] - x[i]) / (raw[i + 1] - raw[i])
        return None
    row["w50_linear_raw"] = interp_w50_linear(row["raw_far"])
    row["w50_linear_raw_mid"] = interp_w50_linear(row["raw_mid"])

    def width_10_90(norm):
        """x at norm==0.1 to x at norm==0.9, linearly interpolated; None if never reached."""
        def cross(level):
            for i in range(len(x) - 1):
                if norm[i] < level <= norm[i + 1]:
                    return x[i] + (level - norm[i]) * (x[i + 1] - x[i]) / (norm[i + 1] - norm[i])
            return None
        lo, hi = cross(0.1), cross(0.9)
        return (hi - lo) if (lo is not None and hi is not None) else None
    row["width_10_90_far"] = width_10_90(row["norm_far"]) if row["norm_far"] is not None else None

    gpu_m = re.search(r"gpu(\d+)", name)
    row["gpu"] = gpu_m.group(1) if gpu_m else "?"
    row["batch"] = "_batch" in name

    log_path = os.path.join(DATA_DIR, "rev17_" + name[len("curve_"):-4] + ".log")
    row.update(parse_log_fields(log_path)) if os.path.exists(log_path) else None
    row["group"] = "low" if (row.get("warm_delta") or 0) <= GROUP_THRESHOLD_CYC else "high"
    with open(csv_path, "rb") as f:
        import hashlib
        row["sha256_12"] = hashlib.sha256(f.read()).hexdigest()[:12]
    return row


# ---------- manual stats (no scipy) ----------

def mann_whitney_u(a, b):
    """Two-sided Mann-Whitney U via the normal approximation with tie correction.

    Returns (U, z, p_two_sided). Standard rank-sum formulation: U = R_a - n_a(n_a+1)/2 where
    R_a is the rank-sum of group a in the pooled, averaged-tie ranking.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = a.size, b.size
    pooled = np.concatenate([a, b])
    order = np.argsort(pooled, kind="mergesort")
    ranks = np.empty(pooled.size, dtype=float)
    sorted_vals = pooled[order]
    i = 0
    while i < pooled.size:
        j = i
        while j + 1 < pooled.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    r_a = ranks[:na].sum()
    u_a = r_a - na * (na + 1) / 2.0
    mu = na * nb / 2.0
    # tie correction
    _, counts = np.unique(pooled, return_counts=True)
    n = na + nb
    tie_term = np.sum(counts ** 3 - counts) / (n * (n - 1)) if n > 1 else 0.0
    sigma2 = na * nb / 12.0 * ((n + 1) - tie_term / n)
    sigma = np.sqrt(max(sigma2, 0.0))
    if sigma == 0:
        return u_a, float("nan"), float("nan")
    z = (u_a - mu) / sigma
    from math import erf
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / np.sqrt(2.0))))
    return float(u_a), float(z), float(p)


def fisher_exact_2x2(table):
    """Two-sided Fisher exact test for a 2x2 table [[a,b],[c,d]], by direct enumeration."""
    a, b = table[0]
    c, d = table[1]
    n = a + b + c + d
    row1, row2 = a + b, c + d
    col1, col2 = a + c, b + d

    def p_of(x):
        return (comb(row1, x) * comb(row2, col1 - x)) / comb(n, col1)

    p_obs = p_of(a)
    total = 0.0
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    for x in range(lo, hi + 1):
        px = p_of(x)
        if px <= p_obs * (1 + 1e-9):
            total += px
    return total


# ---------- report ----------

def main():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "curve_gpu*_s*.csv")))
    runs = [load_run(p) for p in paths]
    empty = [r for r in runs if r["empty"]]
    runs = [r for r in runs if not r["empty"]]

    print(f"loaded {len(runs)} usable runs, {len(empty)} empty file(s): {[r['name'] for r in empty]}")
    print()

    # --- item 2: master table ---
    cols = ["name", "sha256_12", "gpu", "batch", "warm_delta", "group", "hbm_lat", "warm_solo",
            "thr_mid", "thr_far", "w50_linear_raw", "w50_far", "max_rate_mid", "max_rate_far",
            "floor_rate_mid", "floor_rate_far"]
    print("=== ITEM 2: master table ===")
    header = "  ".join(f"{c:>14}" for c in cols)
    print(header)
    for r in runs:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                vals.append(f"{v:14.3f}" if np.isfinite(v) else f"{'NA':>14}")
            elif v is None:
                vals.append(f"{'NA':>14}")
            else:
                vals.append(f"{str(v):>14}")
        print("  ".join(vals))
    print()
    print("NOTE: the 13/7/3/1 split referenced as given context has not been located in this")
    print("repo (checked verify_w50_output.txt sections A-J; none produces that exact split).")
    print("Columns above use the only splits found on disk: group(<=405 low) from")
    print("warm_delta_by_run.tsv, and (separately, not joined here) verify_w50_output.txt's")
    print("per-run B.spread PASS/FAIL and I.grid-adequacy HOLDS/FAILS verdicts.")
    print()

    groups = {"low": [r for r in runs if r["group"] == "low"],
              "high": [r for r in runs if r["group"] == "high"]}
    print(f"group sizes: low={len(groups['low'])} high={len(groups['high'])}")
    print()

    # --- item 3: threshold-artifact test (H_thr), pre-registered before looking ---
    print("=== ITEM 3: H_thr threshold-artifact test ===")
    print("H_thr: low runs have thr_far >~600 AND max_rate_mid >~0.8; high runs have thr_far in 540-590.")
    print("Dead if low runs' thr_far overlaps high runs' range, or if max_rate_mid is also low in low runs.")
    print(f"thr_far is chosen in analyze_curve.py:valley_thr_far (lines 101-117) and resolve_thresholds")
    print(f"(lines 129-151): the valley of the floor-probe hop histogram between 450-650 cyc, cycle-adjusted;")
    print(f"falls back to a partition-centroid formula if no valley is found. Source file: "
          f"{os.path.join(TOOLS_H100_VERIFY, 'analyze_curve.py')}")
    for g in ("low", "high"):
        vals = [r["thr_far"] for r in groups[g]]
        rmid = [r["max_rate_mid"] for r in groups[g]]
        print(f"  {g}: thr_far min/median/max = {min(vals):.1f}/{np.median(vals):.1f}/{max(vals):.1f} cyc  "
              f"(n={len(vals)});  max_rate_mid min/median/max = "
              f"{min(rmid):.3f}/{np.median(rmid):.3f}/{max(rmid):.3f}")
    lo_thr, hi_thr = [r["thr_far"] for r in groups["low"]], [r["thr_far"] for r in groups["high"]]
    overlap = (min(lo_thr) <= max(hi_thr)) and (min(hi_thr) <= max(lo_thr))
    print(f"  thr_far ranges overlap between groups: {overlap}")
    print()

    # --- item 4: warm_delta decomposition ---
    print("=== ITEM 4: warm_delta decomposition (hbm_lat, warm_solo, warm_coex, by group) ===")
    print("  warm_delta = warm_coex_p50 - warm_solo_p50 (confirmed against rev17_gpu5_s1.log:137,")
    print("  156-157: solo=285 coex=676 delta=391). hbm_lat is a calibration constant, not a term")
    print("  of warm_delta -- included only because you asked for it explicitly.")
    for g in ("low", "high"):
        hbm = [r["hbm_lat"] for r in groups[g]]
        solo = [r["warm_solo"] for r in groups[g] if r.get("warm_solo") is not None]
        coex = [r["warm_coex"] for r in groups[g] if r.get("warm_coex") is not None]
        print(f"  {g}: hbm_lat median={np.median(hbm):.1f} (n={len(hbm)})   "
              f"warm_solo median={np.median(solo):.1f} (n={len(solo)})   "
              f"warm_coex median={np.median(coex):.1f} (n={len(coex)})")
    print()

    # --- item 5: floor proxy for T4, Mann-Whitney U ---
    print("=== ITEM 5: floor proxy (floor_rate_mid - floor_rate_far), high vs low ===")
    proxy = {g: [r["floor_rate_mid"] - r["floor_rate_far"] for r in groups[g]] for g in ("low", "high")}
    for g in ("low", "high"):
        p = proxy[g]
        print(f"  {g}: n={len(p)} median={np.median(p):.4f} mean={np.mean(p):.4f}")
    u, z, p = mann_whitney_u(proxy["low"], proxy["high"])
    print(f"  Mann-Whitney U={u:.1f} z={z:.3f} two-sided p={p:.4f}")
    print(f"  {'SEPARATES groups' if p < 0.05 else 'does NOT separate groups at p<0.05'}")
    print()

    # --- item 6: cross-tabs with Fisher's exact ---
    print("=== ITEM 6: cross-tabs (high/low x batch/plain, high/low x gpu), Fisher exact ===")
    batch_tab = [[sum(1 for r in groups[g] if r["batch"] == b) for b in (True, False)] for g in ("low", "high")]
    print(f"  high/low x batch/plain: {batch_tab}  (rows=low,high; cols=batch,plain)")
    print(f"  Fisher exact p = {fisher_exact_2x2(batch_tab):.4f}")
    gpus = sorted(set(r["gpu"] for r in runs))
    for i, j in itertools.combinations(gpus, 2):
        tab = [[sum(1 for r in groups[g] if r["gpu"] == gi) for gi in (i, j)] for g in ("low", "high")]
        print(f"  high/low x gpu({i} vs {j}): {tab}  Fisher exact p = {fisher_exact_2x2(tab):.4f}")
    print()

    # --- item 7: T8 raw points + widths ---
    print("=== ITEM 7 (T8 revisit): 10-90% width per HIGH run, full curve for 3 LOW runs ===")
    for r in groups["high"]:
        w = r["width_10_90_far"]
        print(f"  {r['name']:35}  10-90% width = {w:.2f} MB" if w is not None else
              f"  {r['name']:35}  10-90% width = never reaches 0.9/never leaves 0.1")
    print()
    for r in groups["low"][:3]:
        print(f"  --- {r['name']} full curve (thr_far={r['thr_far']:.1f}) ---")
        for mb, raw, norm in zip(r["sizes"], r["raw_far"], (r["norm_far"] if r["norm_far"] is not None
                                                             else [float('nan')] * len(r["sizes"]))):
            print(f"    {mb:7.2f} MB  raw={raw:.3f}  norm={norm:.3f}")
    print()

    # --- item 8: T9 stressor duration ---
    print("=== ROUND-3 ITEM 1: hybrid pair merged, clean-set stats ===")
    clean14 = {"gpu2_s2":18.43,"gpu5_s1_batch":18.55,"gpu5_s2":19.25,"gpu5_s2_batch":18.25,
               "gpu5_s4_batch":18.81,"gpu5_s8_batch":18.39,"gpu5_s9_batch":18.67,"gpu7_s1":18.74,
               "gpu7_s1_batch":19.30,"gpu7_s3_batch":19.07,"gpu7_s6_batch":19.18,"gpu7_s7_batch":18.74,
               "gpu7_s10_batch":18.85,"gpu7_s11_batch":18.77}
    v14 = np.array(list(clean14.values()))
    print(f"  n=14 (as given): mean={v14.mean():.4f} sd={v14.std(ddof=1):.4f}")
    v13 = np.array([v for k, v in clean14.items() if k != "gpu5_s9_batch"])
    print(f"  drop gpu5_s9_batch (the hybrid-pair CLEAN member, merged with its gpu7_s9_batch")
    print(f"  truncated copy which was already in DISCARD, not CLEAN -- so merging removes it")
    print(f"  from the clean set rather than double counting it): n={len(v13)} mean={v13.mean():.4f} sd={v13.std(ddof=1):.4f}")
    print(f"  your numbers (n=13, mean=18.80, sd=0.34): {'CONFIRMED (within rounding)' if abs(v13.mean()-18.80)<0.02 and abs(v13.std(ddof=1)-0.34)<0.01 else 'close but not exact -- see below'}")
    print()

    print("=== ROUND-3 ITEM 3: warm_coex - hbm_lat and warm_coex - warm_solo, high vs low ===")
    d1 = {g: [r["warm_coex"] - r["hbm_lat"] for r in groups[g] if r.get("warm_coex") is not None] for g in ("low", "high")}
    d2 = {g: [r["warm_coex"] - r["warm_solo"] for r in groups[g] if r.get("warm_coex") is not None] for g in ("low", "high")}
    for g in ("low", "high"):
        print(f"  {g}: warm_coex-hbm_lat median={np.median(d1[g]):.1f} (n={len(d1[g])})   "
              f"warm_coex-warm_solo median={np.median(d2[g]):.1f} (n={len(d2[g])})")
    u1, z1, p1 = mann_whitney_u(d1["low"], d1["high"])
    u2, z2, p2 = mann_whitney_u(d2["low"], d2["high"])
    print(f"  Mann-Whitney warm_coex-hbm_lat:    U={u1:.1f} z={z1:.3f} p={p1:.4f}")
    print(f"  Mann-Whitney warm_coex-warm_solo:  U={u2:.1f} z={z2:.3f} p={p2:.4f}")
    print()

    print("=== ROUND-3 ITEM 4: settle floor_rate (0.16-0.26) vs crossing (75-100MB) for low runs ===")
    print("  Both are true, about DIFFERENT thresholds -- not a contradiction:")
    print("  floor_rate_mid/far (0.16-0.26) is the EVICTION RATE AT THE FLOOR PROBE (near-zero")
    print("  stressor, ~1 MB) -- it describes the floor, not the low runs' ceiling.")
    print("  The 75-100 MB crossing is the stressor SIZE at which max eviction finally reaches 0.5")
    print("  under the run's own adaptive thr_far -- a property of the TOP of the curve, not the floor.")
    print("  Per low run: max_rate at adaptive thr_mid/thr_far, and the stressor MB where the RAW")
    print("  (non-normalized) rate first exceeds 0.5 under each threshold:")
    for r in groups["low"]:
        print(f"    {r['name']:35}  max_rate_mid={r['max_rate_mid']:.3f}  max_rate_far={r['max_rate_far']:.3f}  "
              f"first>0.5@mid={r['w50_linear_raw_mid']}  first>0.5@far={r['w50_linear_raw']}")
    print()

    print("=== ITEM 8 (T9 revisit): stressor duration tied to victim, file:line ===")
    print(f"  h100_verify_rev17_w50build.cu:1477  stress_rounds = n_rounds*32  (upper bound, not the")
    print(f"  actual stop condition)")
    print(f"  h100_verify_rev17_w50build.cu:1226  'if (*stop_flag) break;' inside k_stressor's per-round")
    print(f"  loop -- the real stop condition")
    print(f"  h100_verify_rev17_w50build.cu:1482-1490  k_victim and k_stressor launched together on the")
    print(f"  same go_flag (released concurrently); host syncs s_victim FIRST (line 1487), THEN sets")
    print(f"  *rig.d_stop=1 (line 1488), THEN syncs s_stress (line 1490).")
    print(f"  => stressor duration is NOT fixed: it is tied to the victim's own completion time, capped")
    print(f"  at stress_rounds*32 rounds as an upper bound. StressMeta.rounds_completed (line 1178) is")
    print(f"  hardcoded to the literal 1 at both construction sites (lines 1512, 1583) -- a stub, never")
    print(f"  an actual count. Flagging as rev18 STEP 3.7 mandatory per your instruction.")


if __name__ == "__main__":
    sys.exit(main())
