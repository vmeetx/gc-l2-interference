#!/usr/bin/env python3
"""map_stalls_to_pages.py -- round 8 A2, second half. Read-only, numpy only, zero GPU.

Given a reconstructed victim chain (reconstruct_chain.py) and a set of stall hop indices
(hops with lat_cyc_raw > 5000 at coarse_20.00, per the task spec), maps each stall hop to its
element offset (via the chain walk) and byte offset (offset*4, uint32 elements), then counts
distinct 4 KB / 64 KB / 2 MB pages touched, compared against 1000 random hop-index sets of the
same size (mean and 95% range), plus an offset histogram.

Victim size: F18/F18b used --victim-mb 20 fixed (confirmed in every round-6/7/8 command so
far), so n_elems = 20 MiB / 4 B = 5,242,880 is used as the default here. This is the one
parameter this script cannot verify itself -- it is a fact about how the harness was invoked,
not something derivable from chain reconstruction alone.

BLOCKED for real use: this needs the actual stall hop INDICES from a real A-regime process's
coarse_20.00 row, which live in <DRIVE>\\kernel\\data\\ (confirmed absent on this machine). Without
them, this script can only be exercised on a mechanism-demonstration input, clearly labelled
as such below -- not a real per-process result.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from reconstruct_chain import GlibcRand, chase_fill_chain, walk_hops, self_test  # noqa: E402

VICTIM_MB_DEFAULT = 20
BYTES_PER_ELEM = 4
PAGE_SIZES = {"4KB": 4096, "64KB": 65536, "2MB": 2 * 1024 * 1024}
N_RANDOM_TRIALS = 1000


def pages_touched(byte_offsets, page_size):
    return len(set(b // page_size for b in byte_offsets))


def analyze_stall_set(chain, n_elems, stall_hop_indices, n_hops_total, rng):
    """stall_hop_indices: positions within the 0..n_hops_total-1 walk that stalled."""
    path = walk_hops(chain, n_hops_total)
    stall_offsets = [path[h] * BYTES_PER_ELEM for h in stall_hop_indices]

    real_counts = {name: pages_touched(stall_offsets, sz) for name, sz in PAGE_SIZES.items()}

    k = len(stall_hop_indices)
    random_counts = {name: [] for name in PAGE_SIZES}
    for _ in range(N_RANDOM_TRIALS):
        sample_hops = rng.choice(n_hops_total, size=k, replace=False)
        sample_offsets = [path[h] * BYTES_PER_ELEM for h in sample_hops]
        for name, sz in PAGE_SIZES.items():
            random_counts[name].append(pages_touched(sample_offsets, sz))

    print(f"stall set size k={k}, n_elems={n_elems}, n_hops_total={n_hops_total}")
    for name in PAGE_SIZES:
        real = real_counts[name]
        rand_arr = np.array(random_counts[name])
        lo, hi = np.percentile(rand_arr, [2.5, 97.5])
        print(f"  {name:5} pages: real={real:4d}   random mean={rand_arr.mean():6.1f}  "
              f"95% range=[{lo:.1f}, {hi:.1f}]   "
              f"{'CLUSTERED (fewer than random)' if real < lo else 'no evidence of clustering'}")

    print("  offset histogram (byte offset // 4KB, first 20 distinct pages, sorted):")
    pages4k = sorted(set(o // 4096 for o in stall_offsets))
    print(f"    {pages4k[:20]}")


def main():
    if not self_test():
        return 3
    n_elems = int(sys.argv[1]) if len(sys.argv) > 1 else (VICTIM_MB_DEFAULT * 1024 * 1024) // BYTES_PER_ELEM
    chain, _ = chase_fill_chain(n_elems, seed=1)

    print("=== BLOCKED: no real stall-hop indices available (<DRIVE>\\kernel\\data\\ absent) ===")
    print("Demonstrating the mechanism ONLY, on a synthetic stall set matching the real data's")
    print("reported MAGNITUDE (~100 stalls, regime_attribution_2026-10-24.md / F106) but at")
    print("hop positions chosen by this script, not read from any real process. Not a result.")
    rng = np.random.default_rng(12345)
    demo_stall_hops = sorted(rng.choice(4096, size=100, replace=False).tolist())
    analyze_stall_set(chain, n_elems, demo_stall_hops, 4096, rng)


if __name__ == "__main__":
    sys.exit(main())
