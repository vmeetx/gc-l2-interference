#!/usr/bin/env python3
"""welch_ttest.py — Welch's t-test on the W_interference binary-search trials from two runs.  No GPU needed.

Data: the five per-trial W values (MiB) printed by S11.4b, one set per GPU, as pasted from the logs.

CAVEAT (read before reporting the p-value as evidence about hardware):
  The five values in each group are five bisection trials inside ONE run on ONE GPU.  They share
  the same victim allocation, the same warm state and the same session.  The unit of replication
  for a claim about *between-GPU* differences is the session or the device, and each GPU here
  contributes one session.  This test therefore measures trial-to-trial spread within each
  session.  It does not estimate between-device variance.  A significant p here does NOT show that
  W_interference is hardware-instance-specific.  That claim needs multiple independent sessions
  (fresh allocations, separate processes) per device.  Values are also discrete: they come from
  the bisection grid, so ties are common and the normality assumption of the t-test is weak.
"""
import sys

import numpy as np
from scipy import stats

GPU5 = [9.57, 9.57, 9.80, 9.57, 9.80]          # 5 trials, GPU 5 (as given)
GPU2 = [10.86, 10.98, 10.86, 10.86, 10.98]     # 5 trials, GPU 2 (as given)
ALPHA = 0.05


def describe(name, xs):
    a = np.asarray(xs, dtype=float)
    n = a.size
    mean = a.mean()
    sd = a.std(ddof=1)
    sem = sd / np.sqrt(n)
    lo, hi = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
    print(f"{name}: n={n}  mean={mean:.4f} MiB  std(ddof=1)={sd:.4f}  "
          f"95% CI for mean=[{lo:.4f}, {hi:.4f}]")
    return mean, sd, (lo, hi)


def main():
    print("=== Per-group summary ===")
    describe("GPU 5", GPU5)
    describe("GPU 2", GPU2)

    t, p = stats.ttest_ind(GPU5, GPU2, equal_var=False)
    print(f"\nWelch t-test: t = {t:.4f}   p = {p:.4f}")
    gap = np.mean(GPU2) - np.mean(GPU5)
    print(f"Gap (GPU2 - GPU5) of means: {gap:.3f} MiB")

    print("\n=== Verdict (as specified) ===")
    if p < ALPHA:
        print(f"SIGNIFICANT: the ~{gap:.1f} MB gap between GPUs is real (p={p:.4f}). "
              "W_interference is hardware-instance-specific, not a point estimate. Report as a range.")
    else:
        print(f"NOT SIGNIFICANT: gap is within PLRU noise (p={p:.4f}). "
              "Report as a single point estimate with uncertainty band.")

    print("\n=== Required caveat ===")
    print("This test pools trials within each session as replicates.  The between-GPU claim needs")
    print("independent sessions per device.  Treat the verdict above as a statement about trial")
    print("spread in these two sessions only.  See the docstring and the README.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
