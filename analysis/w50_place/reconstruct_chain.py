#!/usr/bin/env python3
"""reconstruct_chain.py -- round 8 A2. Read-only, numpy only, zero GPU.

Reconstructs chase_fill()'s victim chain exactly as h100_verify_rev17_w50build.cu builds it:
  std::vector<uint32_t> h(n); std::iota(h.begin(), h.end(), 0u);
  for i in [n-1 .. 1]: j = rand() % (i+1); swap(h[i], h[j]);   // Knuth shuffle
  chain[h[i]] = h[(i+1) % n]  for every i
`rand()` is never seeded anywhere in the source (srand is never called, confirmed by grep in an
earlier round, F81) -- glibc's rand() with no srand() call behaves as though srand(1) was
called. This file implements glibc's actual TYPE_3 additive-feedback generator (the algorithm
documented in glibc's random_r.c: degree 31, separation 3, LCG-seeded initial state, 310
discarded outputs before the first real one) -- NOT Python's own random module, which uses a
different (Mersenne Twister) algorithm and would give a different, wrong sequence.

SELF-TEST (run first, every invocation): glibc rand() with srand(1) is widely documented to
produce 1804289383, 846930886, 1681692777, 1714636915, 1957747793 as its first five outputs
(this exact sequence appears in many glibc-rand reference/test contexts independent of this
project). If this file's generator does not reproduce those five values exactly, it aborts
and says so -- per the task's own instruction, not claiming a reconstruction that wasn't
verified.
"""
import sys

DEG = 31
SEP = 3


class GlibcRand:
    """glibc's TYPE_3 random()/rand() algorithm, from random_r.c, re-implemented directly
    (not wrapping libc), so this is portable and auditable without relying on any particular
    host's C runtime behaving the same way."""

    def __init__(self, seed=1):
        if seed == 0:
            seed = 1
        r = [0] * DEG
        r[0] = seed & 0xFFFFFFFF
        word = seed
        for i in range(1, DEG):
            # Park-Miller-style LCG step, exactly as glibc seeds the state array.
            hi = word // 127773
            lo = word % 127773
            word = 16807 * lo - 2836 * hi
            if word < 0:
                word += 2147483647
            r[i] = word & 0xFFFFFFFF
        self.r = r
        self.fptr = SEP
        self.rptr = 0
        # Discard deg*10 outputs to mix the state, exactly as glibc's initstate_r does.
        for _ in range(DEG * 10):
            self._next()

    def _next(self):
        r = self.r
        r[self.fptr] = (r[self.fptr] + r[self.rptr]) & 0xFFFFFFFF
        result = (r[self.fptr] >> 1) & 0x7FFFFFFF
        self.fptr = (self.fptr + 1) % DEG
        self.rptr = (self.rptr + 1) % DEG
        return result

    def rand(self):
        return self._next()


def self_test():
    g = GlibcRand(1)
    expect = [1804289383, 846930886, 1681692777, 1714636915, 1957747793]
    got = [g.rand() for _ in range(5)]
    if got != expect:
        print(f"SELF-TEST FAIL: expected {expect}, got {got}")
        print("Reconstruction NOT verified -- not proceeding to build any chain from this generator.")
        return False
    print(f"SELF-TEST PASS: glibc TYPE_3 generator reproduces the documented srand(1) sequence "
          f"{expect} exactly.")
    return True


def chase_fill_chain(n_elems, seed=1):
    """Exact port of chase_fill()'s host-side construction. Returns (chain, h) where
    chain[idx] = next visited index, matching what k_concurrent_hops/k_stressor's ldcg(arr+idx)
    actually reads on the GPU."""
    g = GlibcRand(seed)
    h = list(range(n_elems))
    for i in range(n_elems - 1, 0, -1):
        j = g.rand() % (i + 1)
        h[i], h[j] = h[j], h[i]
    chain = [0] * n_elems
    for i in range(n_elems):
        chain[h[i]] = h[(i + 1) % n_elems]
    return chain, h


def walk_hops(chain, n_hops, start_idx=0):
    """idx_pre for each hop, matching k_concurrent_hops' own ordering (see round-6 report's
    write_victim_path note): idx value BEFORE the load that produces lat_out[h]."""
    idx = start_idx
    path = []
    for _ in range(n_hops):
        path.append(idx)
        idx = chain[idx]
    return path


def main():
    if not self_test():
        return 3
    if len(sys.argv) < 2:
        print("usage: reconstruct_chain.py <n_elems> [n_hops] [seed]")
        print("(self-test only ran; no chain built without an n_elems argument)")
        return 0
    n = int(sys.argv[1])
    n_hops = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    chain, h = chase_fill_chain(n, seed)
    path = walk_hops(chain, n_hops)
    print(f"n_elems={n} n_hops={n_hops} seed={seed}")
    print(f"first 10 element-index offsets visited: {path[:10]}")
    print(f"first 10 byte offsets (x4): {[4*p for p in path[:10]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
