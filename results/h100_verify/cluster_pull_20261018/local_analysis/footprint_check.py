#!/usr/bin/env python3
"""footprint_check.py — CPU-side walk of the k_victim pointer chase (Rev 16 source).  No GPU needed.

What it simulates (from h100_verify_rev16.cu):
  - chase_fill(n): a Knuth-shuffled single-cycle permutation over n uint32 elements
  - k_victim / hop8: starting at idx = 0, each hop is idx = chain[idx]; rho_confirm uses
    n_rounds = 2048, times 8 hops per round, so 16384 hops per timed walk

What it measures: which array indices and which 128-byte sectors the timed walk visits.

WHAT THIS CAN AND CANNOT SHOW (read before the verdict):
  - One timed walk of 16384 hops touches at most 16384 distinct sectors.  At 128 B per sector
    that is at most 2.0 MiB.  The 3.0 MiB threshold in the verdict is therefore unreachable,
    so the verdict is fixed by construction and does not test anything about the hardware.
  - The warm phase (k_warm) touches every 32 B sector of the whole array, not only the walked
    ones.  The quantity that determines warm residency is the array size, not the timed walk's
    coverage.  This script measures coverage of the timed walk only.
  - The permutation uses Python's random.Random(42), not the C library rand() used by chase_fill.
    The walk statistics are comparable; the exact indices are not.
"""
import random
import sys

HOPS = 16384            # rho_confirm: n_rounds = 2048 x 8 hops per round
SECTOR_BYTES = 128
ELEM_BYTES = 4
THRESHOLD_MIB = 3.0     # verdict threshold from the Rev 16 spec (see caveat above)


def build_chain(n, rng):
    """Knuth shuffle, then the single-cycle successor array: chain[h[i]] = h[(i+1) % n]."""
    h = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i + 1)
        h[i], h[j] = h[j], h[i]
    chain = [0] * n
    for i in range(n):
        chain[h[i]] = h[(i + 1) % n]
    return chain


def walk(chain, hops):
    idx = 0
    visited = set()
    sectors = set()
    for _ in range(hops):
        idx = chain[idx]
        visited.add(idx)
        sectors.add((idx * ELEM_BYTES) // SECTOR_BYTES)
    return visited, sectors


def run(victim_mb):
    n = int(victim_mb * 1024 ** 2 / ELEM_BYTES)
    n &= ~7                                   # rounded down to a multiple of 8, as chase_fill requires
    rng = random.Random(42)
    chain = build_chain(n, rng)
    visited, sectors = walk(chain, HOPS)
    fp_mib = len(sectors) * SECTOR_BYTES / 1024 ** 2
    array_sectors = n * ELEM_BYTES // SECTOR_BYTES
    max_possible_mib = HOPS * SECTOR_BYTES / 1024 ** 2

    print(f"--- victim_mb = {victim_mb}  (n = {n} elements, {array_sectors} sectors = "
          f"{array_sectors * SECTOR_BYTES / 1024 ** 2:.2f} MiB array)")
    print(f"Total hops walked:                 {HOPS}")
    print(f"Unique indices visited:            {len(visited)}")
    print(f"Unique 128-byte sectors touched:   {len(sectors)}")
    print(f"Effective footprint (timed walk):  {fp_mib:.3f} MiB")
    print(f"Max possible for {HOPS} hops:          {max_possible_mib:.3f} MiB (= hops x 128 B)")
    print(f"Fraction of array sectors walked:  {len(sectors) / array_sectors:.4%}")
    if fp_mib < THRESHOLD_MIB:
        print(f"BUG CONFIRMED: footprint ~{fp_mib:.1f} MB, not {victim_mb} MB. Rev17 required.")
    else:
        print(f"BUG HYPOTHESIS WRONG: footprint is {fp_mib:.1f} MB. Current warm_delta numbers are valid.")
    print(f"NOTE: the verdict is fixed by construction: max possible is {max_possible_mib:.2f} MiB, "
          f"which is below the {THRESHOLD_MIB} MiB threshold.  It cannot discriminate.")
    print()


def main():
    for v in (20.0, 20.5):   # Rev15 and Rev16 calibrated values, as given in the spec
        run(v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
