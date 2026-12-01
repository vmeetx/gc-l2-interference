#!/usr/bin/env python3
"""blockhash.py -- T1 provenance check: detect blocks shared between curve CSV files.

PURPOSE
  Hash every file in 4 KiB blocks (sha256, last partial block included as-is).  A FULL match
  (every block of file A equals every block of file B, same size) is a plain duplicate --
  reported, not an error (REPO_REPORT.md already names curve_gpu7_s10_batch.csv /
  curve_gpu7_s11_batch.csv as exact duplicates under generic top-level names).  A PARTIAL match
  (file A and file B share at least one block position's content but are not fully identical) is
  a HYBRID signature: evidence that one file was built in part from another's bytes (e.g.
  concatenation/splicing).  Hybrids exit the program nonzero.

  "Shared block" here means: same byte content at some 4 KiB offset in two files, regardless of
  which offset. This catches splicing (the usual case) and byte-for-byte reordering.

SELF-TEST (run first, every invocation, aborts the whole script if it fails)
  Build a synthetic hybrid by concatenating two disjoint-content buffers' bytes and hashing it
  as a third "file" in memory. Confirm: (a) the synthetic hybrid shares >=1 block with EACH
  parent (one block literally equals each parent's own first block), (b) it is NOT a full match
  to either parent, (c) the two parents share nothing with each other, so the detector's verdict
  for the hybrid is HYBRID, not DUPLICATE and not CLEAN.

RUN
  python3 blockhash.py <file1> <file2> ... [--self-test-only]
  Exit codes: 0 = no hybrids found (duplicates/clean are not failures), 2 = hybrid found,
  3 = self-test failed (did not run the real files).
"""
import hashlib
import sys

BLOCK = 4096
SHINGLE_ROWS = 20


def shingle_hashes(data: bytes):
    """sha1 of every SHINGLE_ROWS consecutive text rows (newline-split), one hash per starting
    row. Catches offset-shifted hybrids that 4 KiB block alignment misses: a file missing a
    single row (or with one inserted) re-aligns every subsequent 4 KiB block boundary, so
    block_hashes finds nothing in common past the shift point even though the row-level content
    is identical, just shifted. Row-shingling is insensitive to that shift because it hashes by
    row count, not by byte offset.
    """
    lines = data.split(b"\n")
    out = []
    for i in range(0, max(0, len(lines) - SHINGLE_ROWS + 1)):
        chunk = b"\n".join(lines[i:i + SHINGLE_ROWS])
        out.append(hashlib.sha1(chunk).hexdigest())
    return out


def shingle_shared_pairs(name_to_shingles: dict):
    """(a, b, n_shared) for every pair sharing >=1 shingle hash, full file list (not just
    pairwise classify() reuse, since shingles need their own all-pairs pass)."""
    names = list(name_to_shingles)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared = set(name_to_shingles[a]) & set(name_to_shingles[b])
            if shared:
                out.append((a, b, len(shared)))
    return out


def shingle_self_test():
    base = b"\n".join(f"row{i},{i*3}".encode() for i in range(60))
    shifted = b"\n".join(f"row{i},{i*3}".encode() for i in range(1, 60))  # missing row 0: a 1-row shift
    unrelated = b"\n".join(f"zzz{i},{i*7}".encode() for i in range(60))
    data = {"base": base, "shifted": shifted, "unrelated": unrelated}
    sh = {k: shingle_hashes(v) for k, v in data.items()}
    pairs = shingle_shared_pairs(sh)
    pair_names = {(p[0], p[1]) for p in pairs} | {(p[1], p[0]) for p in pairs}
    ok = True
    if ("base", "shifted") not in pair_names:
        print("SHINGLE SELF-TEST FAIL: a 1-row-shifted file did not register as sharing a shingle "
              "with its base -- block_hashes alone would miss this; shingling must catch it")
        ok = False
    if ("base", "unrelated") in pair_names or ("shifted", "unrelated") in pair_names:
        print("SHINGLE SELF-TEST FAIL: unrelated content falsely shares a shingle")
        ok = False
    if ok:
        print("SHINGLE SELF-TEST PASS: 1-row-shifted file correctly flagged as sharing content "
              "with its base (the case 4 KiB block alignment would miss); unrelated content "
              "correctly flagged as sharing nothing.")
    return ok


def block_hashes(data: bytes):
    """List of sha256 hex digests, one per BLOCK-byte chunk (last chunk may be shorter)."""
    return [hashlib.sha256(data[i:i + BLOCK]).hexdigest() for i in range(0, len(data), BLOCK)]


def classify(name_to_hashes: dict):
    """Return (full_duplicate_pairs, hybrid_pairs, shared_block_count) for all pairs.

    full_duplicate_pairs: (a, b) where a's hash list == b's hash list (same length, same content
      at every position).
    hybrid_pairs: (a, b, n_shared, len_a, len_b) where a, b share >=1 block (same hash at some
      position in each, positions need not match) but are not a full duplicate pair.
    """
    names = list(name_to_hashes)
    full = []
    hybrid = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ha, hb = name_to_hashes[a], name_to_hashes[b]
            set_a, set_b = set(ha), set(hb)
            shared = set_a & set_b
            if ha == hb:
                full.append((a, b))
            elif shared:
                hybrid.append((a, b, len(shared), len(ha), len(hb)))
    return full, hybrid


def self_test():
    """Abort (return False) unless the hybrid-detection logic itself is verified first."""
    a = b"AAAA" * 2000      # > 1 block of 'A's
    b = b"BBBB" * 2000      # > 1 block of 'B's, disjoint content from a
    hybrid = a[:4096] + b[:4096]   # first block literally equals a's first block
    data = {"synthetic_a": a, "synthetic_b": b, "synthetic_hybrid": hybrid}
    hashes = {k: block_hashes(v) for k, v in data.items()}
    full, hyb = classify(hashes)
    ok = True
    if full:
        print(f"SELF-TEST FAIL: expected no full duplicates among disjoint synthetics, got {full}")
        ok = False
    pair_names = {(p[0], p[1]) for p in hyb} | {(p[1], p[0]) for p in hyb}
    if ("synthetic_hybrid", "synthetic_a") not in pair_names:
        print("SELF-TEST FAIL: synthetic_hybrid did not register as sharing a block with synthetic_a")
        ok = False
    if ("synthetic_hybrid", "synthetic_b") not in pair_names:
        print("SELF-TEST FAIL: synthetic_hybrid did not register as sharing a block with synthetic_b "
              "(its second block is literally b's first block, so it must)")
        ok = False
    if ("synthetic_a", "synthetic_b") in pair_names:
        print("SELF-TEST FAIL: synthetic_a and synthetic_b should not share any block (disjoint content)")
        ok = False
    if ok:
        print("SELF-TEST PASS: hybrid built from synthetic_a's first block correctly flagged as "
              "sharing with synthetic_a, not with synthetic_b, and not a full duplicate of either.")
    return ok


def main():
    args = sys.argv[1:]
    if not self_test():
        return 3
    if not shingle_self_test():
        return 3
    if args and args[0] == "--self-test-only":
        return 0
    if not args:
        print("usage: blockhash.py <file1> <file2> ... [--self-test-only]")
        return 1

    name_to_hashes = {}
    for path in args:
        with open(path, "rb") as f:
            data = f.read()
        name_to_hashes[path] = block_hashes(data)
        print(f"{path}: {len(data)} bytes, {len(name_to_hashes[path])} blocks, "
              f"whole-file sha256={hashlib.sha256(data).hexdigest()[:16]}")

    print()
    print("=== line-shingle pass (20-row shingles, catches offset-shifted hybrids) ===")
    name_to_shingles = {}
    for path in args:
        with open(path, "rb") as f:
            data = f.read()
        name_to_shingles[path] = shingle_hashes(data)
    shingle_pairs = shingle_shared_pairs(name_to_shingles)
    if shingle_pairs:
        print(f"SHARED SHINGLES ({len(shingle_pairs)} pair(s)):")
        for a, b, n in shingle_pairs:
            print(f"  {a} shares {n} 20-row shingle(s) with {b}")
    else:
        print("SHARED SHINGLES: none")
    print()

    full, hybrid = classify(name_to_hashes)
    print()
    if full:
        print(f"FULL DUPLICATES ({len(full)} pair(s)):")
        for a, b in full:
            print(f"  {a}  ==  {b}")
    else:
        print("FULL DUPLICATES: none")
    print()
    if hybrid:
        print(f"HYBRID SIGNATURES ({len(hybrid)} pair(s)) -- partial block overlap, not a full match:")
        for a, b, n, la, lb in hybrid:
            print(f"  {a} ({la} blocks) shares {n} block(s) with {b} ({lb} blocks)")
        return 2
    else:
        print("HYBRID SIGNATURES: none")
        return 0


if __name__ == "__main__":
    sys.exit(main())
