#!/bin/bash
# cuobjdump_sass.sh — checks which SASS load variant ld.global.cg compiles to, for the k_victim kernel.
# Usage: bash cuobjdump_sass.sh [path_to_h100_verify_rev16_binary]
#
# Why the verdict is restricted to the k_victim function body: ldcg() is used by k_victim, k_chase,
# k_partition_hops and k_concurrent_hops, and k_warm uses ld.global.ca.  A whole-binary count cannot
# say which kernel emitted which variant, so the verdict below looks only at the k_victim block.
# The whole-binary counts are still printed for context.

BINARY=${1:-./h100_verify_rev16}

if [ ! -f "$BINARY" ]; then
    echo "ERROR: binary not found at $BINARY"
    echo "Copy h100_verify_rev16 from the H100 node to this machine, then rerun."
    exit 1
fi

SASS=$(mktemp)
trap 'rm -f "$SASS"' EXIT
cuobjdump -sass "$BINARY" > "$SASS" || { echo "ERROR: cuobjdump failed"; exit 1; }

echo "=== All LDG variants in binary (context only) ==="
grep 'LDG' "$SASS" | grep -oE 'LDG[.A-Z0-9]*' | sort | uniq -c | sort -rn

# Extract the body of the k_victim function only: from its 'Function :' header to the next one.
KV_BLOCK=$(awk '/Function : .*k_victim/{f=1; print; next} /Function : /{f=0} f' "$SASS")

echo ""
echo "=== k_victim function (first 40 SASS lines) ==="
echo "$KV_BLOCK" | head -n 40

echo ""
echo "=== Verdict (k_victim body only) ==="
if [ -z "$KV_BLOCK" ]; then
    echo "RESULT: no k_victim function found in the binary.  Check the kernel name, or cuobjdump output."
    exit 1
fi
LDG_CG=$(echo "$KV_BLOCK" | grep 'LDG' | grep -c 'CG' || true)
LDG_STRONG=$(echo "$KV_BLOCK" | grep 'LDG' | grep -c 'STRONG' || true)
LDG_ANY=$(echo "$KV_BLOCK" | grep -c 'LDG' || true)
echo "LDG lines in k_victim:          $LDG_ANY"
echo "  of which contain 'CG':        $LDG_CG"
echo "  of which contain 'STRONG':    $LDG_STRONG"
if [ "$LDG_ANY" -eq 0 ]; then
    echo "RESULT: k_victim contains no LDG instructions.  The chase may have been eliminated."
elif [ "$LDG_CG" -gt 0 ] && [ "$LDG_STRONG" -eq 0 ]; then
    echo "RESULT: k_victim loads compile to LDG.E.CG.  The L2-only caching assumption holds for this kernel."
elif [ "$LDG_STRONG" -gt 0 ]; then
    echo "RESULT: k_victim loads include LDG.E.STRONG.GPU.  Those loads cache at more than L2.  The L2-bypass claim needs revision."
else
    echo "RESULT: k_victim loads do not match CG or STRONG.  Inspect the block above by hand."
fi
