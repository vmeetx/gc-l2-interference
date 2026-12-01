#!/bin/bash
# name_gemv.sh BIN OUTDIR   (MECH T4, docs/prereg/MECH_2026-11-10.md; cluster side, one GPU process, no batch)
# Runs gateup1 as the be once (pairs --mode t0 --be gateup1: cuBLASLt be path, no hp) under nsys_one.sh (CUDA trace
# only, no counters), prints the cuBLAS kernel name(s), then dumps sm_90 SASS of that kernel from the cuBLAS library
# that contains it and reports bulk-copy / TMA opcodes. Last line: H4_POSSIBLE (UTMALDG/UBLKCP/UTMAPF/UBLKPF/UTMACCTL
# found) or H4_DEAD (kernel found, none present) or H4_UNKNOWN (kernel or library not found).
set -u
BIN=${1:?usage: name_gemv.sh BIN OUTDIR}; OUT=${2:?usage: name_gemv.sh BIN OUTDIR}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NSYS1=$HERE/nsys_one.sh; [ -f "$NSYS1" ] || NSYS1=$HERE/../src/pairs/nsys_one.sh   # flat deploy dir or repo
command -v nsys > /dev/null 2>&1 || { echo "nsys not on PATH"; echo H4_UNKNOWN; exit 1; }
mkdir -p "$OUT"
bash "$NSYS1" "$OUT" -- "$BIN" --mode t0 --be gateup1 --out "$OUT/proc" --cell name_gemv
KS=$OUT/nsys_cuda_gpu_kern_sum.csv
[ -s "$KS" ] || { echo "no kernel summary ($KS); see $OUT/nsys_profile.log"; echo H4_UNKNOWN; exit 1; }
# Name column = last field; our own kernels start with k_ / spin_
names=$(python3 -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); [print(x['Name']) for x in r if not x['Name'].startswith(('k_','spin_','void k_','void spin_'))]" "$KS")
[ -n "$names" ] || { echo "no cuBLAS kernel in $KS"; echo H4_UNKNOWN; exit 1; }
echo "cuBLAS kernel(s) for gateup1:"; printf '  %s\n' "$names"
LIBS=$(ldd "$BIN" | awk '/libcublas/ {print $3}')
verdict=H4_UNKNOWN
while IFS= read -r nm; do
    tok=$(sed -E 's/^void //; s/[<(].*//; s/.*:://' <<< "$nm")   # leading identifier, e.g. gemv2T_kernel_val or sm90_xmma_...
    for lib in $LIBS; do
        cuobjdump -sass -arch sm_90 "$lib" 2> /dev/null | awk -v t="$tok" '
            /Function : / { p = index($0, t) > 0; if (p) { print; n++ } next }
            p && /(UTMALDG|UBLKCP|UTMAPF|UBLKPF|UTMACCTL|UTMASTG|UTMAREDG)/ { hit++ ; if (hit <= 5) print "   " $0 }
            END { printf "SUMMARY lib functions=%d bulk_ops=%d\n", n + 0, hit + 0 }' > "$OUT/sass_$tok.txt"
        s=$(grep SUMMARY "$OUT/sass_$tok.txt")
        nf=$(sed -E 's/.*functions=([0-9]+).*/\1/' <<< "$s"); nb=$(sed -E 's/.*bulk_ops=([0-9]+).*/\1/' <<< "$s")
        [ "$nf" -gt 0 ] || continue
        echo "$tok in $lib: $nf matching function(s), $nb bulk-copy/TMA opcode(s)"; grep '^   ' "$OUT/sass_$tok.txt" | head -5
        if [ "$nb" -gt 0 ]; then verdict=H4_POSSIBLE; elif [ "$verdict" != H4_POSSIBLE ]; then verdict=H4_DEAD; fi
    done
done <<< "$names"
echo "$verdict"
