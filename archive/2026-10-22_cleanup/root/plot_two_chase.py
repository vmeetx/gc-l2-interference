#!/usr/bin/env python3
"""plot_two_chase.py — plots and summary for two_chase TSV output.

Usage:  python3 plot_two_chase.py [two_chase.tsv] [outdir]
Input:  the TSV written by two_chase (lines starting with '#' are skipped).
Output: coex_A_heatmap.png, coex_B_heatmap.png, max_coex_heatmap.png, regime_scatter.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TARGET = 39.35        # dashed line: S_A + S_B = TARGET
SLOW_LIMIT = 1.5      # "still fast" = coex below 1.5x the solo baseline

path = sys.argv[1] if len(sys.argv) > 1 else "two_chase.tsv"
outdir = sys.argv[2] if len(sys.argv) > 2 else "."

with open(path) as f:
    lines = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
header = lines[0].split("\t")
rows = [{k: float(v) for k, v in zip(header, ln.split("\t"))} for ln in lines[1:]]

sizes = sorted({int(r["S_A_mb"]) for r in rows})
pos = {s: i for i, s in enumerate(sizes)}
n = len(sizes)
grid = {k: np.full((n, n), np.nan) for k in ("coex_A", "coex_B", "max")}
for r in rows:
    i, j = pos[int(r["S_A_mb"])], pos[int(r["S_B_mb"])]
    grid["coex_A"][i, j] = r["coex_A"]
    grid["coex_B"][i, j] = r["coex_B"]
    grid["max"][i, j] = max(r["coex_A"], r["coex_B"])


def heatmap(name, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(grid[name], origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(sizes, rotation=90)
    ax.set_yticks(range(n))
    ax.set_yticklabels(sizes)
    ax.set_xlabel("S_B (MB)")
    ax.set_ylabel("S_A (MB)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="p50 cycles")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{name}_heatmap.png"), dpi=150)
    plt.close(fig)


heatmap("coex_A", "coex_A (p50 cycles)")
heatmap("coex_B", "coex_B (p50 cycles)")
heatmap("max", "max(coex_A, coex_B) (p50 cycles)")

# Regime scatter: green = both victims below SLOW_LIMIT x solo, red = at least one slowed.
fast = [r for r in rows if r["coex_A"] < SLOW_LIMIT * r["solo_A"] and r["coex_B"] < SLOW_LIMIT * r["solo_B"]]
slow = [r for r in rows if r not in fast]

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter([r["S_A_mb"] for r in fast], [r["S_B_mb"] for r in fast], c="green", label="both < 1.5x solo")
ax.scatter([r["S_A_mb"] for r in slow], [r["S_B_mb"] for r in slow], c="red", label="at least one slowed")
xs = np.linspace(0, TARGET, 100)
ax.plot(xs, TARGET - xs, "k--", label=f"S_A + S_B = {TARGET}")
ax.set_xlabel("S_A (MB)")
ax.set_ylabel("S_B (MB)")
ax.set_xlim(0, max(sizes) + 2)
ax.set_ylim(0, max(sizes) + 2)
ax.set_title("Regime by (S_A, S_B)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, "regime_scatter.png"), dpi=150)
plt.close(fig)

# Largest S_A + S_B among the fast pairs.
best_sum = None
for r in fast:
    s = r["S_A_mb"] + r["S_B_mb"]
    if best_sum is None or s > best_sum:
        best_sum = s
if best_sum is None:
    print("No (S_A, S_B) pair has both coex latencies below 1.5x solo.")
else:
    ties = [r for r in fast if r["S_A_mb"] + r["S_B_mb"] == best_sum]
    for r in ties:
        print(f"Largest S_A+S_B with both coex < {SLOW_LIMIT}x solo: "
              f"S_A={r['S_A_mb']:.0f} MB  S_B={r['S_B_mb']:.0f} MB  sum={best_sum:.0f} MB  "
              f"(coex_A={r['coex_A']:.0f} vs solo_A={r['solo_A']:.0f};  "
              f"coex_B={r['coex_B']:.0f} vs solo_B={r['solo_B']:.0f})")
