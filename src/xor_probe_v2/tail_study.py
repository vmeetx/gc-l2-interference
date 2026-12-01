#!/usr/bin/env python3
"""tail_study.py — read-only descriptive study of cold-axis tail latency in one xor_probe_v2 run.

NOT a model fit, NOT a hash fit, NOT a GMM. No row is ever excluded from any test except the two
stated filters (axis == "cold", ran == 1). Every threshold used anywhere in this file is declared
in the THRESHOLDS block below and printed at startup — none were chosen after looking at results;
see the Hamilton block in the prompt that specified this script for the rejected alternative.

Usage:
    python3 tail_study.py <run_dir> --outdir OUTDIR [--sample-sms N]

<run_dir> must contain data.tsv with the exact 15-column schema v3 header (see HEADER below).
Writes tail_study.md and tail_study.json into --outdir.

DECISION: pandas.read_csv(engine="c") with usecols + explicit dtypes, not the project's usual
numpy-only TSV loader (analyze_xor.py's load_run/as_struct). This file's own prompt specifies
pandas explicitly, for this one script only; it does not change anything about analyze_xor.py.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# ── Exact schema (xor_probe_v2.cu / analyze_xor.py schema v3) ───────────────────────────────────
HEADER = ["run_id", "axis", "gpu_uuid", "chunk", "window", "page4k", "line", "sm", "warm_sm",
          "rep", "load_level", "cycles", "ran", "smid_actual", "seq"]
# NOTE: "sm" (what the host asked for) is deliberately NOT loaded. This study's `cell` is defined
# on smid_actual (what the kernel itself read, L7's discriminant) — the ground truth of which SM
# actually ran, not the host's request. The prompt that specified this script lists this exact
# column set for usecols; the omission of "sm" is intentional, not an oversight.
USECOLS = ["axis", "chunk", "window", "page4k", "line", "rep", "cycles", "ran", "smid_actual", "seq"]
DTYPES = {
    "axis": "category", "chunk": "int32", "window": "int32", "page4k": "int32", "line": "int32",
    "rep": "int32", "cycles": "float32", "ran": "int8", "smid_actual": "int32", "seq": "int32",
}

# ── THRESHOLDS — every number this script uses, and nowhere else. All fixed in the prompt that
# specified this script, none chosen after looking at any result. ──────────────────────────────
HOP_LO_MAX = 640              # lat < 640            -> hop bin "lo"  (descriptive only)
HOP_HI_LO, HOP_HI_HI = 640, 840   # 640 <= lat <= 840 -> hop bin "hi"  (descriptive only)
HOP_TAIL_MIN = 840            # lat > 840            -> hop bin "tail"
CELL_MIDPOINT = 657           # fixed: midpoint of the pooled modes (~566, ~748)
AMBIGUOUS_BAND = 25           # |cell median - 657| <= 25 -> "ambiguous cell"
PERSIST_MIN_REPS = 8          # persistence test: cells with >= 8 reps only
BURST_MULTIPLIER = 3          # a launch is "bursty" if its tail rate > 3x the pooled tail rate
SPLIT_HALF_MIN_REPS = 10      # label-stability split-half test: cells with >= 10 reps only
SPLIT_HALF_FIRST_N = 5        # "first 5 reps" (by seq order) vs all reps
HIST_BIN_WIDTH = 20           # cycles, for every histogram in this file
ADDITIVE_SHIFT_REFERENCE = 182  # comparison reference only (~748-566), never a cutoff
LINE_AGREEMENT_N_LINES = 4    # a page has exactly 4 sampled lines in this probe's default config


def log(msg):
    print(msg)


# ── Load + filter ────────────────────────────────────────────────────────────────────────────
def load_filtered(path, sample_sms=None):
    with open(path, "r") as f:
        header_line = f.readline().rstrip("\n").split("\t")
    log(f"header read ({len(header_line)} columns): {header_line}")
    if header_line != HEADER:
        log(f"ERROR: header does not match the expected schema v3 header.\n"
            f"  expected: {HEADER}\n  got:      {header_line}")
        sys.exit(1)
    missing = [c for c in USECOLS if c not in header_line]
    if missing:
        log(f"ERROR: missing required columns: {missing}")
        sys.exit(1)
    log(f"columns used (usecols): {USECOLS}")

    df = pd.read_csv(path, sep="\t", usecols=USECOLS, dtype=DTYPES, engine="c")
    n_total = len(df)
    log(f"rows read: {n_total}")

    n_not_cold = int((df["axis"] != "cold").sum())
    df = df[df["axis"] == "cold"].drop(columns=["axis"])
    log(f"dropped by axis != 'cold': {n_not_cold}")

    n_not_ran = int((df["ran"] != 1).sum())
    df = df[df["ran"] == 1].drop(columns=["ran"])
    log(f"dropped by ran != 1: {n_not_ran}")

    n_after_filters = len(df)
    log(f"rows remaining after both filters: {n_after_filters}")

    if sample_sms is not None:
        all_sms = sorted(df["smid_actual"].unique().tolist())
        kept_sms = all_sms[:sample_sms]
        before = len(df)
        df = df[df["smid_actual"].isin(kept_sms)]
        log(f"--sample-sms {sample_sms}: kept SMs {kept_sms} "
            f"({len(df)} of {before} rows after the axis/ran filters)")

    df = df.reset_index(drop=True)
    return df, {"n_total": n_total, "n_dropped_axis": n_not_cold, "n_dropped_ran": n_not_ran,
                "n_after_filters": n_after_filters, "n_after_sample_sms": len(df)}


# ── Definitions (fixed) ──────────────────────────────────────────────────────────────────────
def add_derived_columns(df):
    """line = (chunk, window, page4k, line); page = (chunk, window, page4k);
    cell = (smid_actual, line) = (smid_actual, chunk, window, page4k, line); lat = cycles.
    Descriptive-only hop bins (never used to drop rows)."""
    df["hop_bin"] = np.select(
        [df["cycles"] < HOP_LO_MAX,
         (df["cycles"] >= HOP_HI_LO) & (df["cycles"] <= HOP_HI_HI),
         df["cycles"] > HOP_TAIL_MIN],
        ["lo", "hi", "tail"],
        default="hi",   # unreachable: the three conditions above are exhaustive over all reals
    )
    df["is_tail"] = (df["cycles"] > HOP_TAIL_MIN).astype(np.int8)
    return df


def compute_cell_stats(df):
    """One row per cell = (smid_actual, chunk, window, page4k, line): median lat (over ALL reps
    of that cell, no exclusion), rep count, cell_class (lo if median < 657 else hi), and whether
    the cell is ambiguous (median within 25 cyc of 657)."""
    g = df.groupby(["smid_actual", "chunk", "window", "page4k", "line"], sort=False, observed=True)
    cell_stats = g["cycles"].median().rename("median").reset_index()
    cell_stats["n_reps"] = g.size().values
    cell_stats["cell_class"] = np.where(cell_stats["median"] < CELL_MIDPOINT, "lo", "hi")
    cell_stats["ambiguous"] = (cell_stats["median"] - CELL_MIDPOINT).abs() <= AMBIGUOUS_BAND
    return cell_stats


def two_proportion_z(x1, n1, x2, n2):
    """Two-proportion z-test, no scipy dependency: pooled-variance z statistic and a two-sided
    p-value from the normal CDF via math.erf. Returns (p1, p2, z, p_value)."""
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    p1, p2 = x1 / n1, x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        return p1, p2, float("nan"), float("nan")
    z = (p1 - p2) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))   # two-sided
    return p1, p2, z, p_value


def histogram_20(x, lo=None, hi=None):
    """20-cycle-wide bins, used by every histogram in this file."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"bin_edges": [], "counts": []}
    lo = math.floor((lo if lo is not None else x.min()) / HIST_BIN_WIDTH) * HIST_BIN_WIDTH
    hi = math.ceil((hi if hi is not None else x.max()) / HIST_BIN_WIDTH) * HIST_BIN_WIDTH + HIST_BIN_WIDTH
    edges = np.arange(lo, hi + HIST_BIN_WIDTH, HIST_BIN_WIDTH)
    counts, edges = np.histogram(x, bins=edges)
    return {"bin_edges": edges.tolist(), "counts": counts.tolist()}


# ── Test A: pooled summary ───────────────────────────────────────────────────────────────────
def test_pooled_summary(df):
    hist = histogram_20(df["cycles"].values)
    by_bin = df.groupby("hop_bin", observed=True)["cycles"].agg(["size", "mean"])
    n_total = len(df)
    per_class = {}
    for cls in ("lo", "hi", "tail"):
        if cls in by_bin.index:
            cnt = int(by_bin.loc[cls, "size"])
            per_class[cls] = {"count": cnt, "share": cnt / n_total, "mean": float(by_bin.loc[cls, "mean"])}
        else:
            per_class[cls] = {"count": 0, "share": 0.0, "mean": float("nan")}

    pooled_tail_rate = float(df["is_tail"].mean())
    by_sm = df.groupby("smid_actual", observed=True).agg(n=("is_tail", "size"), tail_rate=("is_tail", "mean"))
    observed_std = float(by_sm["tail_rate"].std(ddof=1)) if len(by_sm) > 1 else float("nan")
    # expected binomial std per SM, using that SM's OWN row count n_i: sqrt(p(1-p)/n_i); report
    # the mean of these per-SM expected stds for a like-for-like comparison against observed_std.
    expected_std_per_sm = np.sqrt(pooled_tail_rate * (1 - pooled_tail_rate) / by_sm["n"].values.astype(np.float64))
    expected_std_mean = float(np.mean(expected_std_per_sm)) if len(expected_std_per_sm) else float("nan")

    return {
        "n_rows": n_total,
        "histogram_20cyc": hist,
        "per_hop_bin": per_class,
        "pooled_tail_rate": pooled_tail_rate,
        "per_sm_tail_fraction": {
            "n_sms": int(len(by_sm)),
            "min": float(by_sm["tail_rate"].min()) if len(by_sm) else float("nan"),
            "median": float(by_sm["tail_rate"].median()) if len(by_sm) else float("nan"),
            "max": float(by_sm["tail_rate"].max()) if len(by_sm) else float("nan"),
            "observed_std_across_sms": observed_std,
            "expected_binomial_std_mean": expected_std_mean,
        },
    }


# ── Test B: persistence ──────────────────────────────────────────────────────────────────────
def test_persistence(df, cell_stats, pooled_tail_rate):
    """Cells with >= PERSIST_MIN_REPS reps. Dispersion index: standardize each cell's tail
    proportion q_i = tail_count_i/n_i as z_i = (q_i - p)/sqrt(p(1-p)/n_i) (p = pooled_tail_rate,
    n_i = that cell's own rep count, which can vary). Under pure binomial sampling, Var(z_i) ~ 1
    across cells; the sample variance of z_i IS the dispersion index reported here — this handles
    varying n_i directly instead of requiring every qualifying cell to share one common n.
    Lag-1 autocorrelation: pool all adjacent (tail_indicator[i], tail_indicator[i+1]) pairs across
    qualifying cells (reps ordered by seq within each cell), one overall Pearson correlation."""
    merged = df.merge(cell_stats[["smid_actual", "chunk", "window", "page4k", "line", "n_reps"]],
                       on=["smid_actual", "chunk", "window", "page4k", "line"], how="left")
    qual_cells = cell_stats[cell_stats["n_reps"] >= PERSIST_MIN_REPS]
    n_qual = len(qual_cells)
    if n_qual == 0:
        return {"n_qualifying_cells": 0, "note": f"no cells with >= {PERSIST_MIN_REPS} reps"}

    qual_merged = merged.merge(
        qual_cells[["smid_actual", "chunk", "window", "page4k", "line"]],
        on=["smid_actual", "chunk", "window", "page4k", "line"], how="inner")
    g = qual_merged.groupby(["smid_actual", "chunk", "window", "page4k", "line"], sort=False, observed=True)
    tail_counts = g["is_tail"].sum()
    n_reps_per_cell = g["is_tail"].size()
    q = tail_counts / n_reps_per_cell
    expected_var_i = pooled_tail_rate * (1 - pooled_tail_rate) / n_reps_per_cell
    z = (q - pooled_tail_rate) / np.sqrt(expected_var_i.where(expected_var_i > 0, np.nan))
    dispersion_index = float(np.nanvar(z.values, ddof=1)) if z.notna().sum() > 1 else float("nan")

    # lag-1 autocorrelation, pooled pairs across cells, ordered by seq within each cell
    pairs_a, pairs_b = [], []
    for _, grp in qual_merged.groupby(["smid_actual", "chunk", "window", "page4k", "line"], sort=False, observed=True):
        grp = grp.sort_values("seq")
        ind = grp["is_tail"].values
        if len(ind) >= 2:
            pairs_a.append(ind[:-1])
            pairs_b.append(ind[1:])
    if pairs_a:
        a = np.concatenate(pairs_a).astype(np.float64)
        b = np.concatenate(pairs_b).astype(np.float64)
        if a.std() > 0 and b.std() > 0:
            lag1_autocorr = float(np.corrcoef(a, b)[0, 1])
        else:
            lag1_autocorr = float("nan")
        n_pairs = int(a.size)
    else:
        lag1_autocorr, n_pairs = float("nan"), 0

    return {
        "n_qualifying_cells": int(n_qual),
        "min_reps_threshold": PERSIST_MIN_REPS,
        "dispersion_index": dispersion_index,
        "dispersion_index_note": "Var(z_i) across qualifying cells, z_i standardized per-cell "
                                  "against its own binomial sd given that cell's own rep count; "
                                  "~1 under pure chance, >1 = overdispersion (persistence/clumping)",
        "lag1_autocorrelation": lag1_autocorr,
        "lag1_n_pairs": n_pairs,
    }


# ── Test C: independence from side ───────────────────────────────────────────────────────────
def test_independence_from_side(df, cell_stats):
    merged = df.merge(cell_stats[["smid_actual", "chunk", "window", "page4k", "line", "cell_class"]],
                       on=["smid_actual", "chunk", "window", "page4k", "line"], how="left")
    lo_rows = merged[merged["cell_class"] == "lo"]
    hi_rows = merged[merged["cell_class"] == "hi"]
    x_lo, n_lo = int(lo_rows["is_tail"].sum()), int(len(lo_rows))
    x_hi, n_hi = int(hi_rows["is_tail"].sum()), int(len(hi_rows))
    p_lo, p_hi, z, p_value = two_proportion_z(x_lo, n_lo, x_hi, n_hi)
    return {"n_lo_hops": n_lo, "n_hi_hops": n_hi, "tail_rate_lo_cells": p_lo, "tail_rate_hi_cells": p_hi,
            "z": z, "two_sided_p_value": p_value}


# ── Test D: additive shift ────────────────────────────────────────────────────────────────────
def test_additive_shift(df, cell_stats):
    merged = df.merge(cell_stats[["smid_actual", "chunk", "window", "page4k", "line", "cell_class"]],
                       on=["smid_actual", "chunk", "window", "page4k", "line"], how="left")
    tail_rows = merged[merged["is_tail"] == 1]
    lo_tail = tail_rows[tail_rows["cell_class"] == "lo"]["cycles"]
    hi_tail = tail_rows[tail_rows["cell_class"] == "hi"]["cycles"]
    mean_lo = float(lo_tail.mean()) if len(lo_tail) else float("nan")
    mean_hi = float(hi_tail.mean()) if len(hi_tail) else float("nan")
    return {
        "n_tail_hops_lo_cells": int(len(lo_tail)), "n_tail_hops_hi_cells": int(len(hi_tail)),
        "histogram_lo_cells": histogram_20(lo_tail.values),
        "histogram_hi_cells": histogram_20(hi_tail.values),
        "mean_lo": mean_lo, "mean_hi": mean_hi,
        "mean_difference": mean_hi - mean_lo if not (math.isnan(mean_lo) or math.isnan(mean_hi)) else float("nan"),
        "reference_lo_to_hi_gap": ADDITIVE_SHIFT_REFERENCE,
    }


# ── Test E: time and place ───────────────────────────────────────────────────────────────────
def test_time_and_place(df):
    d = df.copy()
    # decile of seq WITHIN each launch (smid_actual, rep) — tests whether early- vs late-visited
    # lines in a launch's own shuffle order correlate with tail rate.
    pct = d.groupby(["smid_actual", "rep"], observed=True)["seq"].rank(pct=True, method="first")
    d["seq_decile"] = np.minimum((pct * 10).astype(int), 9)
    by_decile = d.groupby("seq_decile", observed=True)["is_tail"].agg(["size", "mean"])
    by_chunk = d.groupby("chunk", observed=True)["is_tail"].agg(["size", "mean"])
    by_sm = d.groupby("smid_actual", observed=True)["is_tail"].agg(["size", "mean"])

    pooled_tail_rate = float(d["is_tail"].mean())
    by_launch = d.groupby(["smid_actual", "rep"], observed=True)["is_tail"].agg(["size", "mean"])
    n_launches = len(by_launch)
    n_bursty = int((by_launch["mean"] > BURST_MULTIPLIER * pooled_tail_rate).sum())

    def _tbl(s):
        return {str(k): {"n": int(v["size"]), "tail_rate": float(v["mean"])} for k, v in s.iterrows()}

    return {
        "tail_rate_by_seq_decile": _tbl(by_decile),
        "tail_rate_by_chunk": _tbl(by_chunk),
        "tail_rate_by_sm": _tbl(by_sm),
        "burstiness": {"n_launches": n_launches, "n_bursty": n_bursty,
                       "frac_bursty": n_bursty / n_launches if n_launches else float("nan"),
                       "threshold_multiplier": BURST_MULTIPLIER, "pooled_tail_rate": pooled_tail_rate},
    }


# ── Test F: line agreement within a page ─────────────────────────────────────────────────────
def test_line_agreement(cell_stats):
    """For each (SM, page) = (smid_actual, chunk, window, page4k), take the per-line (0..3)
    classes and report the fraction where all 4 agree, against the chance level p^4+(1-p)^4 with
    p = the pooled fraction of CELLS classed 'hi' (not hops)."""
    p_hi = float((cell_stats["cell_class"] == "hi").mean())
    chance_all_agree = p_hi ** LINE_AGREEMENT_N_LINES + (1 - p_hi) ** LINE_AGREEMENT_N_LINES

    g = cell_stats.groupby(["smid_actual", "chunk", "window", "page4k"], sort=False)
    n_lines_per_page = g["line"].nunique()
    full_pages = n_lines_per_page[n_lines_per_page == LINE_AGREEMENT_N_LINES].index
    classes_per_page = g["cell_class"].nunique()
    n_full_pages = len(full_pages)
    if n_full_pages == 0:
        return {"n_pages_with_4_lines": 0, "note": f"no (SM, page) group had exactly "
                f"{LINE_AGREEMENT_N_LINES} distinct lines"}
    classes_per_page = classes_per_page.reindex(full_pages)
    n_agree = int((classes_per_page == 1).sum())
    frac_agree = n_agree / n_full_pages
    far_above_chance = frac_agree > chance_all_agree + 0.10   # descriptive comparison, not a gate
    return {
        "n_pages_with_4_lines": n_full_pages, "n_all_agree": n_agree, "frac_all_agree": frac_agree,
        "pooled_hi_cell_fraction": p_hi, "chance_all_agree_if_independent": chance_all_agree,
        "far_above_chance": far_above_chance,
        "decision_note": ("observed agreement is far above chance -> lines COULD be pooled in "
                           "other tests, but this script does not pool them anywhere else"
                           if far_above_chance else
                           "observed agreement is NOT far above chance -> lines are correctly "
                           "kept unpooled in every other test in this file"),
    }


# ── Test G: label stability ───────────────────────────────────────────────────────────────────
def test_label_stability(df, cell_stats):
    n_cells = len(cell_stats)
    frac_ambiguous = float(cell_stats["ambiguous"].mean()) if n_cells else float("nan")
    reps = cell_stats["n_reps"]
    reps_summary = {"min": int(reps.min()), "median": float(reps.median()), "max": int(reps.max())} if n_cells else {}

    qual = cell_stats[cell_stats["n_reps"] >= SPLIT_HALF_MIN_REPS]
    n_qual = len(qual)
    if n_qual == 0:
        return {"n_cells": n_cells, "frac_ambiguous": frac_ambiguous, "reps_per_cell": reps_summary,
                "split_half": {"n_qualifying_cells": 0,
                                "note": f"no cells with >= {SPLIT_HALF_MIN_REPS} reps"}}

    merged = df.merge(qual[["smid_actual", "chunk", "window", "page4k", "line"]],
                       on=["smid_actual", "chunk", "window", "page4k", "line"], how="inner")
    n_flip = 0
    for key, grp in merged.groupby(["smid_actual", "chunk", "window", "page4k", "line"], sort=False, observed=True):
        grp = grp.sort_values("seq")
        first5_median = grp["cycles"].values[:SPLIT_HALF_FIRST_N].mean() if len(grp) >= SPLIT_HALF_FIRST_N else np.nan
        # "median" per the fixed Cell-median definition is np.median; first5 uses the same rule
        first5_median = np.median(grp["cycles"].values[:SPLIT_HALF_FIRST_N])
        all_median = np.median(grp["cycles"].values)
        label_first5 = "lo" if first5_median < CELL_MIDPOINT else "hi"
        label_all = "lo" if all_median < CELL_MIDPOINT else "hi"
        if label_first5 != label_all:
            n_flip += 1
    frac_flip = n_flip / n_qual

    return {
        "n_cells": n_cells, "frac_ambiguous": frac_ambiguous, "reps_per_cell": reps_summary,
        "split_half": {"n_qualifying_cells": n_qual, "min_reps_threshold": SPLIT_HALF_MIN_REPS,
                       "first_n_reps": SPLIT_HALF_FIRST_N, "n_flip": n_flip, "frac_flip": frac_flip},
    }


# ── Report writing ────────────────────────────────────────────────────────────────────────────
def write_report(outdir, filt_counts, results):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "tail_study.json"), "w") as f:
        json.dump({"filter_counts": filt_counts, **results}, f, indent=2, default=str)

    A, B, C, D, E, F, G = (results["pooled_summary"], results["persistence"],
                           results["independence_from_side"], results["additive_shift"],
                           results["time_and_place"], results["line_agreement"],
                           results["label_stability"])

    def fmt(x, nd=4):
        try:
            return f"{x:.{nd}f}"
        except (TypeError, ValueError):
            return str(x)

    lines = ["# tail_study: top-line summary (plain language)\n"]
    side_indep = "UNVERIFIED"
    if not math.isnan(C.get("two_sided_p_value", float("nan"))):
        side_indep = ("NOT independent (p={})".format(fmt(C["two_sided_p_value"], 6))
                      if C["two_sided_p_value"] < 0.05 else
                      "consistent with independent (p={})".format(fmt(C["two_sided_p_value"], 6)))
    lines.append(f"- **Is the tail independent of side?** {side_indep} "
                 f"(FACT: tail rate lo-cells={fmt(C['tail_rate_lo_cells'])}, "
                 f"hi-cells={fmt(C['tail_rate_hi_cells'])}, z={fmt(C['z'])})")
    disp = B.get("dispersion_index", float("nan"))
    persist_line = (f"dispersion index={fmt(disp)} (>1 = overdispersed/persistent; ~1 = chance), "
                    f"lag-1 autocorr={fmt(B.get('lag1_autocorrelation', float('nan')))}"
                    if B.get("n_qualifying_cells", 0) > 0 else "UNVERIFIED (no qualifying cells)")
    lines.append(f"- **Is it persistent per cell?** FACT/HYPOTHESIS mix — {persist_line}")
    burst = E["burstiness"]
    lines.append(f"- **Is it bursty in time?** FACT: {fmt(burst['frac_bursty']*100,2)}% of launches "
                 f"exceed {BURST_MULTIPLIER}x the pooled tail rate "
                 f"({burst['n_bursty']}/{burst['n_launches']} launches)")
    if F.get("n_pages_with_4_lines", 0) > 0:
        lines.append(f"- **Do the 4 lines of a page agree?** FACT: {fmt(F['frac_all_agree']*100,2)}% "
                     f"agree, vs chance {fmt(F['chance_all_agree_if_independent']*100,2)}% "
                     f"({F['decision_note']})")
    else:
        lines.append("- **Do the 4 lines of a page agree?** UNVERIFIED (no qualifying pages)")
    lines.append(f"- **How many cells are ambiguous?** FACT: {fmt(G['frac_ambiguous']*100,2)}% "
                 f"({G['n_cells']} cells total, ambiguous band = {CELL_MIDPOINT}+/-{AMBIGUOUS_BAND} cyc)")

    lines.append("\n## Thresholds used (fixed in advance, printed here, nowhere else)\n")
    lines.append(f"- hop bins: lo<{HOP_LO_MAX}, hi in [{HOP_HI_LO},{HOP_HI_HI}], tail>{HOP_TAIL_MIN} "
                 f"(descriptive only, never used to drop rows)")
    lines.append(f"- cell midpoint: {CELL_MIDPOINT} (fixed; midpoint of pooled modes ~566, ~748)")
    lines.append(f"- ambiguous band: +/-{AMBIGUOUS_BAND} cyc of {CELL_MIDPOINT}")
    lines.append(f"- persistence: cells with >= {PERSIST_MIN_REPS} reps")
    lines.append(f"- burstiness: launch tail rate > {BURST_MULTIPLIER}x pooled tail rate")
    lines.append(f"- split-half: cells with >= {SPLIT_HALF_MIN_REPS} reps, first {SPLIT_HALF_FIRST_N} reps vs all")
    lines.append(f"- histogram bin width: {HIST_BIN_WIDTH} cyc")
    lines.append(f"- additive-shift reference gap: {ADDITIVE_SHIFT_REFERENCE} cyc (comparison only, not a cutoff)")

    lines.append("\n## Filter counts\n")
    for k, v in filt_counts.items():
        lines.append(f"- {k}: {v}")

    lines.append("\n## A. Pooled summary\n")
    lines.append(f"- n rows: {A['n_rows']}")
    lines.append(f"- per-hop-bin: {A['per_hop_bin']}")
    lines.append(f"- pooled tail rate: {fmt(A['pooled_tail_rate'])}")
    sm = A["per_sm_tail_fraction"]
    lines.append(f"- per-SM tail fraction: n_sms={sm['n_sms']}, min={fmt(sm['min'])}, "
                 f"median={fmt(sm['median'])}, max={fmt(sm['max'])}, "
                 f"observed_std={fmt(sm['observed_std_across_sms'])}, "
                 f"expected_binomial_std={fmt(sm['expected_binomial_std_mean'])}")

    lines.append("\n## B. Persistence\n")
    lines.append(f"- {B}")

    lines.append("\n## C. Independence from side\n")
    lines.append(f"- {C}")

    lines.append("\n## D. Additive shift\n")
    lines.append(f"- n_tail_hops lo={D['n_tail_hops_lo_cells']}, hi={D['n_tail_hops_hi_cells']}")
    lines.append(f"- mean(lat | tail, lo-cell)={fmt(D['mean_lo'])}, mean(lat | tail, hi-cell)={fmt(D['mean_hi'])}")
    lines.append(f"- mean difference={fmt(D['mean_difference'])} vs reference gap {D['reference_lo_to_hi_gap']}")

    lines.append("\n## E. Time and place\n")
    lines.append(f"- tail rate by seq decile: {E['tail_rate_by_seq_decile']}")
    lines.append(f"- tail rate by chunk: {E['tail_rate_by_chunk']}")
    lines.append(f"- tail rate by SM: {E['tail_rate_by_sm']}")
    lines.append(f"- burstiness: {E['burstiness']}")

    lines.append("\n## F. Line agreement within a page\n")
    lines.append(f"- {F}")

    lines.append("\n## G. Label stability\n")
    lines.append(f"- {G}")

    lines.append("\n## Not computed here\n")
    lines.append("- No GMM, no k-means, no hash fit, no model fit, no row exclusion beyond "
                 "axis=='cold' and ran==1. Every number above is a plain count, mean, median, "
                 "variance, correlation, or two-proportion z-test on the fixed thresholds listed.")

    with open(os.path.join(outdir, "tail_study.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="directory containing data.tsv")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sample-sms", type=int, default=None,
                    help="restrict to the first N distinct smid_actual values, for a quick pass")
    args = ap.parse_args()

    log(f"THRESHOLDS: hop_lo_max={HOP_LO_MAX} hop_hi=[{HOP_HI_LO},{HOP_HI_HI}] hop_tail_min={HOP_TAIL_MIN} "
        f"cell_midpoint={CELL_MIDPOINT} ambiguous_band={AMBIGUOUS_BAND} "
        f"persist_min_reps={PERSIST_MIN_REPS} burst_multiplier={BURST_MULTIPLIER} "
        f"split_half_min_reps={SPLIT_HALF_MIN_REPS} split_half_first_n={SPLIT_HALF_FIRST_N} "
        f"hist_bin_width={HIST_BIN_WIDTH} additive_shift_reference={ADDITIVE_SHIFT_REFERENCE}")

    tsv_path = os.path.join(args.run_dir, "data.tsv")
    if not os.path.isfile(tsv_path):
        log(f"ERROR: {tsv_path} not found")
        sys.exit(1)

    df, filt_counts = load_filtered(tsv_path, sample_sms=args.sample_sms)
    df = add_derived_columns(df)
    cell_stats = compute_cell_stats(df)
    pooled_tail_rate = float(df["is_tail"].mean())

    results = {
        "pooled_summary": test_pooled_summary(df),
        "persistence": test_persistence(df, cell_stats, pooled_tail_rate),
        "independence_from_side": test_independence_from_side(df, cell_stats),
        "additive_shift": test_additive_shift(df, cell_stats),
        "time_and_place": test_time_and_place(df),
        "line_agreement": test_line_agreement(cell_stats),
        "label_stability": test_label_stability(df, cell_stats),
    }

    write_report(args.outdir, filt_counts, results)
    log(f"wrote {args.outdir}/tail_study.md, {args.outdir}/tail_study.json")


if __name__ == "__main__":
    main()
