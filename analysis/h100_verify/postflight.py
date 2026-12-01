#!/usr/bin/env python3
"""postflight.py -- round 8 section 5. Read-only, numpy only, from output files only.

Checks, per the task's own literal list:
  - row count complete for the hop count used;
  - null_delta = 0;
  - floor eviction at thr 540 <= 0.005;
  - solo 293 +/- 3, l2 295 +/- 3, hbm 692 +/- 3;
  - the cal/sweep clock ratio within +/- 0.2%;
  - pmon label CLEAN / TENANT_IDLE / CONTAMINATED / MPS_ON;
  - binary sha256 present in the RUN record.
Also reports: regime (evict@100 MiB at the fixed hop count >= 0.5), giant-stall count per
level, window length (us) per level.

"The RUN record" -- batch_round7.sh/batch_round8.sh write PREFLIGHT, not a file literally
named RUN (that was w50run.sh's convention). This reads PREFLIGHT for binary_sha256, our_pid,
t0, t1 -- flagging the naming mismatch here rather than silently assuming one.

Run:  python postflight.py <run_dir>          (one run directory, e.g. batch_root/d1/out's
                                                 PARENT, i.e. batch_root/d1)
      python postflight.py <batch_root> --all  (every immediate subdirectory)
"""
import argparse
import glob
import math
import os
import re
import sys

import numpy as np

EVICT_THR = 540.0
STALL_THR = 5000.0
FLOOR_EVICT_MAX = 0.005
SOLO_EXPECT, SOLO_TOL = 293.0, 3.0
L2_EXPECT, L2_TOL = 295.0, 3.0
HBM_EXPECT, HBM_TOL = 692.0, 3.0
CLOCK_RATIO_TOL = 0.002
WATCHDOG_MARGIN = 10
WATCHDOG_DENSITY_MIN = 0.9
DEFAULT_HOPS = 4096


def read_preflight(run_dir):
    path = os.path.join(run_dir, "PREFLIGHT")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, _, v = line.strip().partition("=")
                out[k] = v
    return out


def read_cal_json(outdir):
    """Minimal JSON reader (no library): this file's own producer (cal_write) writes a flat
    "key": value object, one entry per line -- a plain regex scan is enough and avoids a new
    dependency, matching this project's established no-extra-library style."""
    path = os.path.join(outdir, "calibration.json")
    out = {}
    if not os.path.exists(path):
        return out, path
    text = open(path).read()
    for m in re.finditer(r'"([a-zA-Z0-9_]+)":\s*([-0-9.eE]+|true|false|"[^"]*")', text):
        k, v = m.group(1), m.group(2)
        if v in ("true", "false"):
            out[k] = (v == "true")
        elif v.startswith('"'):
            out[k] = v.strip('"')
        else:
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out, path


def read_evict_curve(outdir):
    path = os.path.join(outdir, "evict_curve.csv")
    rows = {}
    if not os.path.exists(path):
        return rows, path
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if parts[0] == "label":
                continue
            lab, mb, hop, raw, clk, _adj = parts
            key = ("floor" if lab == "floor" else "coarse", round(float(mb), 2))
            rows.setdefault(key, []).append((int(hop), float(raw), float(clk)))
    return rows, path


def expected_hop_count(preflight):
    argv = preflight.get("argv", "")
    m = re.search(r"--victim-hops\s+(\d+)", argv)
    return int(m.group(1)) if m else DEFAULT_HOPS


def label_pmon(run_dir, preflight):
    log = os.path.join(run_dir, "pmon.log")
    if not os.path.exists(log) or os.path.getsize(log) == 0:
        return "UNWATCHED (no pmon.log)"
    our_pid = preflight.get("our_pid", "")
    t0 = preflight.get("t0"); t1 = preflight.get("t1")

    data_re = re.compile(r"^\S+\s+\S+\s+\S+\s+(\S+)\s+\S+\s+(\S+)\s+(\S+)")
    foreign_active = foreign_any = 0
    mps_seen = 0
    distinct_samples = set()
    with open(log) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            pid = parts[3]
            if not (pid == "-" or pid.isdigit()):
                continue  # header/legend line slipped in without '#', same fix as run_w50.sh
            distinct_samples.add((parts[0], parts[1]))
            cmd = parts[-1].lower()
            if "mps" in cmd:
                mps_seen += 1
                continue
            if pid in ("-", our_pid):
                continue
            sm, mem = parts[5], parts[6]
            active = (sm.replace(".", "", 1).isdigit() and float(sm) > 0) or \
                     (mem.replace(".", "", 1).isdigit() and float(mem) > 0)
            foreign_any += 1
            if active:
                foreign_active += 1

    if mps_seen > 0:
        base = "MPS_ON"
    elif foreign_active > 0:
        base = "CONTAMINATED"
    elif foreign_any > 0:
        base = "TENANT_IDLE"
    else:
        base = "CLEAN"

    if t0 and t1:
        expected = (int(t1) - int(t0)) + 2 * WATCHDOG_MARGIN
        if len(distinct_samples) < expected * WATCHDOG_DENSITY_MIN:
            base += "+UNWATCHED"
    return base


def check_run(run_dir):
    outdir = os.path.join(run_dir, "out")
    if not os.path.isdir(outdir):
        outdir = run_dir  # base's own runs have no "out" subdirectory
    preflight = read_preflight(run_dir)
    cal, cal_path = read_cal_json(outdir)
    curve, curve_path = read_evict_curve(outdir)
    n_hops = expected_hop_count(preflight)

    results = []

    def add(name, ok, detail):
        results.append((name, "PASS" if ok else "FAIL", detail))

    # row count complete
    if curve:
        bad = [k for k, v in curve.items() if len(v) != n_hops]
        add("row_count_complete", len(bad) == 0,
            f"expected {n_hops} hops/point; {len(bad)} point(s) off: {bad[:5]}" if bad
            else f"all points have exactly {n_hops} rows")
    else:
        add("row_count_complete", False, f"evict_curve.csv not found at {curve_path}")

    # null_delta = 0
    nd = cal.get("null_delta_cyc")
    add("null_delta_eq_0", nd == 0.0, f"null_delta_cyc={nd}")

    # floor eviction at thr 540 <= 0.005
    floor_rows = curve.get(("floor", list(k[1] for k in curve if k[0] == "floor")[0])) \
        if any(k[0] == "floor" for k in curve) else None
    if floor_rows:
        raw = np.array([r[1] for r in floor_rows])
        frac = float(np.mean(raw > EVICT_THR))
        add("floor_evict_540_le_0.005", frac <= FLOOR_EVICT_MAX, f"floor evict@540={frac:.4f}")
    else:
        add("floor_evict_540_le_0.005", False, "no floor row in evict_curve.csv")

    # solo/l2/hbm reference values
    for key, expect, tol, name in (
        ("warm_solo_p50_cyc", SOLO_EXPECT, SOLO_TOL, "solo"),
        ("l2_lat_cyc", L2_EXPECT, L2_TOL, "l2"),
        ("hbm_lat_cyc", HBM_EXPECT, HBM_TOL, "hbm"),
    ):
        v = cal.get(key)
        if v is None:
            add(f"{name}_in_range", False, f"{key} missing from {cal_path}")
        else:
            add(f"{name}_in_range", abs(v - expect) <= tol, f"{key}={v} (expect {expect}+/-{tol})")

    # cal/sweep clock ratio, within +/-0.2%, parsed from stdout.log
    stdout_path = os.path.join(run_dir, "stdout.log")
    ratios = []
    if os.path.exists(stdout_path):
        with open(stdout_path) as f:
            for line in f:
                m = re.search(r"ratio cal/sweep = ([\d.]+)", line)
                if m:
                    ratios.append(float(m.group(1)))
    if ratios:
        lo, hi = min(ratios), max(ratios)
        ok = (abs(lo - 1.0) <= CLOCK_RATIO_TOL) and (abs(hi - 1.0) <= CLOCK_RATIO_TOL)
        add("clock_ratio_in_range", ok, f"n={len(ratios)} min={lo:.5f} max={hi:.5f}")
    else:
        add("clock_ratio_in_range", False, "no '[sweep] SM clock ... ratio cal/sweep' lines found")

    # pmon label
    label = label_pmon(run_dir, preflight)
    add("pmon_label", label in ("CLEAN", "TENANT_IDLE", "MPS_ON"), f"label={label}")

    # binary sha256 present -- in PREFLIGHT, not a "RUN" file (naming mismatch flagged)
    sha = preflight.get("binary_sha256")
    add("binary_sha256_present", bool(sha), f"PREFLIGHT binary_sha256={sha!r} "
        f"(note: task says 'RUN record'; batch_round7/8.sh write 'PREFLIGHT', not 'RUN')")

    # --- descriptive: regime, stall count, window length, per level ---
    descr = []
    for (lab, mb), rows in sorted(curve.items()):
        if lab != "coarse" or len(rows) <= 1:
            continue
        rows_sorted = sorted(rows, key=lambda r: r[0])[1:]  # skip hop 0
        raw = np.array([r[1] for r in rows_sorted])
        clk = np.array([r[2] for r in rows_sorted])
        evict_frac = float(np.mean(raw > EVICT_THR))
        stalls = int(np.sum(raw > STALL_THR))
        window_us = float(np.sum(raw / clk) * 1e6)
        descr.append((mb, evict_frac, stalls, window_us))

    return results, descr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--all", action="store_true", help="path is a batch root; check every immediate subdir")
    args = ap.parse_args()

    run_dirs = sorted(d for d in glob.glob(os.path.join(args.path, "*")) if os.path.isdir(d)) \
        if args.all else [args.path]

    for run_dir in run_dirs:
        name = os.path.basename(run_dir)
        print(f"\n=== {name} ===")
        results, descr = check_run(run_dir)
        for check, verdict, detail in results:
            print(f"  [{verdict:4}] {check:28} {detail}")
        n_fail = sum(1 for _, v, _ in results if v == "FAIL")
        print(f"  -- {len(results) - n_fail}/{len(results)} PASS --")

        if descr:
            print(f"  regime (evict@100 >= 0.5 = A):")
            at100 = [d for d in descr if abs(d[0] - 100.00) < 0.01]
            if at100:
                _, ef, st, w = at100[0]
                print(f"    evict@100={ef:.3f} -> {'A' if ef >= 0.5 else 'B'}  "
                      f"stalls@100={st}  window_us@100={w:.1f}")
            print(f"  per-level stall count / window (us):")
            for mb, ef, st, w in descr:
                print(f"    {mb:7.2f} MiB  evict={ef:.3f}  stalls={st:4d}  window_us={w:9.1f}")


if __name__ == "__main__":
    sys.exit(main())
