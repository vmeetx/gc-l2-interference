#!/bin/bash
# check_sass.sh — GATE_SASS (L1: survival) and GATE_ORDER (L2/L5: ordering), run before anything else.
# Usage: bash check_sass.sh <binary>
#
# ROUND 4 REWRITE: the previous version's consumer detection was a substring grep
# (`grep "$op_dest"`), which produced false OKs on real cluster SASS:
#   - "LDG.E.64.CONSTANT R2, desc[UR6][R2.64]" matched a search for "R6" via the substring inside
#     "UR6" — a uniform register (UR6) is not Rn (R6); they're different register files entirely.
#   - "IMAD.MOV.U32 R9, RZ, RZ, RZ" matched a search for "R9" even though R9 there is the
#     DESTINATION operand (written, not read) — grep can't tell operand position from a substring.
# Both cases are exactly what let the old script report GATE_ORDER "OK" on SASS that actually
# showed the ordering bug (the real smoke run's k_pin_time_double had its only in-window load be
# the addrs[] pointer fetch, not the timed load — H1+H2 both visible in that one SASS block).
#
# Fix: real operand tokenization in Python (split on commas outside brackets, drop the destination
# operand, match register numbers with a boundary that rejects a preceding 'U', and treat Rn.64 as
# reading both Rn and Rn+1). A self-test with the exact lines above runs FIRST and the whole script
# aborts if it doesn't pass — a parser that can't be trusted on known cases can't be trusted on
# unknown ones either.
set -u
BIN="${1:-}"
if [ -z "$BIN" ] || [ ! -f "$BIN" ]; then
    echo "usage: $0 <binary>"
    exit 1
fi
if ! command -v cuobjdump >/dev/null 2>&1; then
    echo "check_sass.sh: cuobjdump not found on PATH"
    exit 1
fi
PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
    echo "check_sass.sh: no python3/python found on PATH — needed for real SASS operand parsing"
    exit 1
fi

SASS_FILE="$(mktemp)"
cuobjdump -sass "$BIN" > "$SASS_FILE" 2>/dev/null
if [ ! -s "$SASS_FILE" ]; then
    echo "check_sass.sh: cuobjdump produced no output for $BIN"
    rm -f "$SASS_FILE"
    exit 1
fi

"$PY" - "$SASS_FILE" <<'PYEOF'
import re
import sys

sass_path = sys.argv[1]
with open(sass_path, encoding="utf-8", errors="replace") as f:
    sass = f.read()

# ── Operand parsing (replaces the old substring grep entirely) ──────────────────────────────────
def operands_of(line):
    """Strip cuobjdump's leading '/*0020*/' address-offset marker and an optional predicate
    prefix (@P0 / @!P0), split the opcode from its operand list, and split operands on commas
    that are NOT inside [...] or (...) (SASS addressing modes use brackets, e.g.
    desc[UR6][R2.64], which contain their own internal structure).
    CAUGHT BY THIS SCRIPT'S OWN LOCAL TEST (not the self-test above, a separate check against
    synthetic cuobjdump-shaped text with the /*hex*/ marker present): without stripping the
    marker first, split(None,1) treats '/*0020*/' as the opcode and the REAL opcode ends up
    inside "operands", so dest_reg() silently fails on every real line. The self-test cases
    above don't have the marker, so they didn't catch this — a reminder that a self-test only
    covers what it's given, not everything a real cuobjdump line can look like."""
    line = re.sub(r'^\s*/\*[0-9a-fA-F]+\*/\s*', '', line.strip())
    line = re.sub(r'^\s*@!?P\d+\s+', '', line.strip())
    line = line.rstrip(';').strip()
    parts = line.split(None, 1)
    if len(parts) < 2:
        return []
    operand_str = parts[1]
    operands, depth, cur = [], 0, ''
    for ch in operand_str:
        if ch in '[(':
            depth += 1
        elif ch in '])':
            depth -= 1
        if ch == ',' and depth == 0:
            operands.append(cur)
            cur = ''
        else:
            cur += ch
    if cur:
        operands.append(cur)
    return [o.strip() for o in operands]

_REG_RE = re.compile(r'(?<![A-Za-z])R(\d+)(\.64)?\b')

def _reads_reg(operand_text, reg_num):
    """True if operand_text reads register R<reg_num> as Rn (never Un — the lookbehind in
    _REG_RE rejects a preceding letter, so 'UR6' never matches a search for R6). Rn.64 denotes a
    64-bit pair starting at Rn, so it counts as reading both Rn and Rn+1."""
    for m in _REG_RE.finditer(operand_text):
        n = int(m.group(1))
        is64 = bool(m.group(2))
        if n == reg_num:
            return True
        if is64 and n == reg_num - 1:
            return True
    return False

def consumes_as_source(line, reg_name):
    """True if `line` reads register `reg_name` (e.g. "R6") as a SOURCE operand — i.e. any
    operand EXCEPT the first (the destination, for every SASS instruction shape this script
    encounters: LDG.E.STRONG.GPU Rd,[addr]; IMAD Rd,Ra,Rb,Rc; etc.)."""
    reg_num = int(reg_name[1:])
    ops = operands_of(line)
    if len(ops) < 2:
        return False
    return any(_reads_reg(o, reg_num) for o in ops[1:])

def dest_reg(line):
    """First operand's register name, e.g. 'R6' from 'LDG.E.STRONG.GPU R6, [R4.64]'. None if the
    first operand isn't a plain register (predicate destinations, etc. — not needed here). LDG
    path only — ATOM/ATOMG use dest_reg_atom below, which has a different operand layout."""
    ops = operands_of(line)
    if not ops:
        return None
    m = re.match(r'^(R\d+)\b', ops[0].strip())
    return m.group(1) if m else None

def dest_reg_atom(line):
    """Destination register for an ATOM/ATOMG instruction. Unlike LDG, the first operand is a
    predicate destination (PT or P<n>, the atom's own completion predicate), and the GPR result
    comes NEXT — e.g. 'ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], RZ' has destination R2,
    not PT. Skips leading P-operands, then requires the next operand to be a plain Rn; returns
    None (never guesses) if that operand is RZ or anything else that isn't a GPR — the caller
    reports that as a FAIL ('result discarded or not a GPR'), not a silent skip. Only looks at the
    first operand slot after the predicates, so the address expression (desc[UR6][R2.64]) is never
    a candidate, regardless of what registers it happens to contain."""
    ops = operands_of(line)
    idx = 0
    while idx < len(ops) and re.match(r'^P(T|\d+)$', ops[idx].strip()):
        idx += 1
    if idx >= len(ops):
        return None
    m = re.match(r'^(R\d+)$', ops[idx].strip())
    return m.group(1) if m else None


def self_test():
    cases = [
        ("LDG.E.64.CONSTANT R2, desc[UR6][R2.64]", "R6", False,
         "UR6 is a uniform register, not R6 — must not match via substring"),
        ("IMAD.MOV.U32 R9, RZ, RZ, RZ", "R9", False,
         "R9 here is the DESTINATION operand (written), not a consumer"),
        ("IADD3 R10, R6, R4, RZ", "R6", True,
         "R6 appears as a genuine SOURCE operand (2nd position)"),
    ]
    ok = True
    print("== check_sass.sh self-test (must pass before anything else runs) ==")
    for line, reg, expected, why in cases:
        got = consumes_as_source(line, reg)
        status = "OK" if got == expected else "SELF-TEST FAIL"
        print(f"  [{status}] consumes_as_source({line!r}, {reg!r}) = {got} (expected {expected}: {why})")
        if got != expected:
            ok = False
    return ok

# ATOM_PATTERN: \bATOMG?(\.|\s) — accepts ATOM (generic) and ATOMG (global), rejects ATOMS
# (shared — a different memory space's atomic, not the one this file times) and REDG (a reduction
# with no return value — see the GATE_SASS note below). Shared by the survival count and
# GATE_ORDER's k_pin_time_atomic check so the two can't drift apart.
ATOM_PATTERN = r'\bATOMG?(\.|\s)'

def self_test_atom_regex():
    cases = [
        ("ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], RZ ;", True,
         "ATOMG must match; the old regex missed it"),
        ("ATOM.E.ADD.STRONG.GPU PT, R2, [R2.64], RZ ;", True,
         "plain ATOM (generic) must still match"),
        ("ATOMS.CAST.SPIN R3, [R0], R2, R3 ;", False,
         "ATOMS is a shared-memory atomic, not the global one this file times"),
        ("REDG.E.ADD.STRONG.GPU desc[UR6][R2.64], R5 ;", False,
         "REDG is a reduction (no return value) — see GATE_SASS's demotion note"),
    ]
    ok = True
    print("== check_sass.sh ATOM-regex self-test ==")
    for line, expected, why in cases:
        got = bool(re.search(ATOM_PATTERN, line))
        status = "OK" if got == expected else "SELF-TEST FAIL"
        print(f"  [{status}] re.search(ATOM_PATTERN, {line!r}) -> {got} (expected {expected}: {why})")
        if got != expected:
            ok = False
    return ok

def self_test_atom_dest():
    ok = True
    print("== check_sass.sh ATOM-destination self-test ==")

    line1 = "ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], RZ ;"
    got1 = dest_reg_atom(line1)
    status1 = "OK" if got1 == "R2" else "SELF-TEST FAIL"
    print(f"  [{status1}] dest_reg_atom({line1!r}) = {got1!r} (expected 'R2': skip predicate dest PT, "
          f"take the next operand)")
    if got1 != "R2":
        ok = False

    line2 = "ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR6][R2.64], RZ ;"
    got2 = dest_reg_atom(line2)
    status2 = "OK" if got2 is None else "SELF-TEST FAIL"
    print(f"  [{status2}] dest_reg_atom({line2!r}) = {got2!r} (expected None: RZ is a discarded "
          f"result, not a GPR destination)")
    if got2 is not None:
        ok = False

    # End-to-end consumer-search simulation, matching check_order's real loop exactly: the search
    # starts strictly AFTER the atom line's own index, so the atom line (and the registers inside
    # its own address expression) are structurally excluded from ever being found as their own
    # consumer — not merely hoped to not match.
    consumer_line = "ISETP.NE.U32.AND P1, PT, R2, -0x1, PT ;"
    between = [line1, consumer_line]
    reg = got1
    consumer = None
    for l in between[1:]:   # strictly after index 0 (the atom line itself)
        if reg and consumes_as_source(l, reg):
            consumer = l
            break
    status3 = "OK" if consumer == consumer_line else "SELF-TEST FAIL"
    print(f"  [{status3}] consumer search over [atom_line, ISETP] for {reg!r} -> {consumer!r} "
          f"(expected the ISETP line, never the atom line's own address expression)")
    if consumer != consumer_line:
        ok = False
    return ok

if not self_test():
    print("\ncheck_sass.sh: SELF-TEST FAILED — the operand parser cannot be trusted; aborting.")
    sys.exit(1)
print()
if not self_test_atom_regex():
    print("\ncheck_sass.sh: ATOM-REGEX SELF-TEST FAILED — aborting.")
    sys.exit(1)
print()
if not self_test_atom_dest():
    print("\ncheck_sass.sh: ATOM-DESTINATION SELF-TEST FAILED — aborting.")
    sys.exit(1)
print()

# ── Per-function attribution ─────────────────────────────────────────────────────────────────
def extract_function(name):
    out = []
    in_fn = False
    for line in sass.splitlines():
        if re.match(r'^\s*Function\s*:', line):
            in_fn = name in line
            continue
        if in_fn:
            out.append(line)
    return out

FAIL = False

print("== GATE_SASS: survival (>=1 LDG.E.STRONG.GPU, or ATOM for the atomic kernel) ==")
for k in ("k_flush", "k_hog", "k_pin_time_loads", "k_pin_time_double"):
    block = extract_function(k)
    n = sum(1 for l in block if "LDG.E.STRONG.GPU" in l)
    print(f"  {k}: {n} LDG.E.STRONG.GPU")
    if n < 1:
        print(f"  GATE_SASS FAIL: {k} has 0 LDG.E.STRONG.GPU")
        FAIL = True

block = extract_function("k_pin_chase")
n_chase = sum(1 for l in block if "LDG.E.STRONG.GPU" in l)
print(f"  k_pin_chase: {n_chase} LDG.E.STRONG.GPU")
# ASSERTION, not a loose >=1: the kernel does hops-1 untimed loop-body loads (one static LDG site,
# executed hops-1 times at runtime) plus exactly one timed_ldcg call outside the loop (a second,
# distinct static LDG site, inside the combined predicate block). A real compile that shows 1
# instead of 2 means either the two sites got merged/shared by ptxas, or the attribution itself is
# wrong — either way this is now a FAIL, not a silent pass, until that's explained.
if n_chase != 2:
    print(f"  GATE_SASS FAIL: k_pin_chase expected exactly 2 LDG.E.STRONG.GPU sites "
          f"(one untimed loop-body load, one timed_ldcg call outside the loop) — found {n_chase}.")
    FAIL = True

block = extract_function("k_pin_time_atomic")
n_atom = sum(1 for l in block if re.search(ATOM_PATTERN, l))
print(f"  k_pin_time_atomic: {n_atom} ATOM/ATOMG")
if n_atom < 1:
    if any("REDG" in l for l in block):
        print("  atomic demoted to REDG (result unused, no return value, cannot be timed)")
    print("  GATE_SASS FAIL: k_pin_time_atomic has 0 ATOM/ATOMG instructions")
    FAIL = True

print("\n== GATE_ORDER: address LDG before first CS2R; timed LDG/ATOM + a real SOURCE-operand "
      "consumer, both between the two CS2R reads ==")

def check_order(name, op_pattern, require_addr_fetch_before=True, dest_fn=dest_reg, discard_msg=None):
    global FAIL
    block = extract_function(name)
    cs2r_idx = [i for i, l in enumerate(block) if "CS2R" in l]
    if len(cs2r_idx) < 2:
        print(f"  {name}: could not find two CS2R lines (found {len(cs2r_idx)})")
        print(f"  GATE_ORDER FAIL: {name}")
        FAIL = True
        return
    l1, l2 = cs2r_idx[0], cs2r_idx[1]
    if require_addr_fetch_before:
        before = block[:l1]
        addr_ldg = [l for l in before if re.search(r'LDG\.E\.64', l)]
        if not addr_ldg:
            print(f"  {name}: no address-fetch LDG.E.64 found before the first CS2R (item 2 / L5)")
            print(f"  GATE_ORDER FAIL: {name}")
            FAIL = True
            return
    between = block[l1:l2 + 1]
    op_line = None
    op_line_idx = None
    for i, l in enumerate(between):
        if re.search(op_pattern, l):
            op_line = l
            op_line_idx = i
            break
    if op_line is None:
        print(f"  {name}: no {op_pattern} instruction between the first two CS2R reads")
        print(f"  GATE_ORDER FAIL: {name}")
        print("  --- offending region ---")
        for l in between:
            print("   ", l)
        print("  ------------------------")
        FAIL = True
        return
    reg = dest_fn(op_line)
    if reg is None:
        if discard_msg:
            print(f"  {name}: {discard_msg}: {op_line.strip()}")
            print(f"  GATE_ORDER FAIL: {name}")
        else:
            print(f"  {name}: could not extract a destination register from: {op_line.strip()}")
            print(f"  GATE_ORDER FAIL: {name} (parser could not read this line — manual check needed)")
        FAIL = True
        return
    consumer = None
    for l in between[op_line_idx + 1:]:
        if consumes_as_source(l, reg):
            consumer = l
            break
    if consumer is None:
        print(f"  {name}: dest reg {reg} from '{op_line.strip()}' has no genuine SOURCE-operand "
              f"consumer before the second CS2R")
        print(f"  GATE_ORDER FAIL: {name}")
        print("  --- offending region ---")
        for l in between:
            print("   ", l)
        print("  ------------------------")
        FAIL = True
        return
    print(f"  {name}: OK ({op_pattern} -> {reg} -> consumed by: {consumer.strip()})")

for k in ("k_pin_time_loads", "k_pin_time_double"):
    check_order(k, r'LDG\.E\.STRONG\.GPU')
check_order("k_pin_time_atomic", ATOM_PATTERN, dest_fn=dest_reg_atom,
            discard_msg="result discarded or not a GPR: cannot be consumed")
# k_pin_chase's address is a dependent chain (idx = v each hop), not a separate addrs[] fetch —
# no address-fetch LDG.E.64 is expected before its first CS2R.
check_order("k_pin_chase", r'LDG\.E\.STRONG\.GPU', require_addr_fetch_before=False)

print()
if FAIL:
    print("check_sass.sh: FAIL — do not run the matrix on this binary.")
    sys.exit(1)
print("check_sass.sh: all gates passed.")
sys.exit(0)
PYEOF
RC=$?
rm -f "$SASS_FILE"
exit $RC
