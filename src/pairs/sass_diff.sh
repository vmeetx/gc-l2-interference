#!/bin/bash
# sass_diff.sh NEWDIR REFDIR OUTDIR: build pairs.cu in both dirs (sm_90 cubin), dump SASS of
# k_concurrent_hops_dep only, print "identical" or the diff line count; exit 0 iff identical.
NEW=${1:?NEWDIR}; REF=${2:?REFDIR}; OUT=${3:?OUTDIR}; mkdir -p "$OUT"
for t in new:$NEW ref:$REF; do
    n=${t%%:*}; d=${t#*:}
    nvcc -O2 -arch=sm_90 -std=c++17 -cubin "$d/pairs.cu" -o "$OUT/$n.cubin" || { echo "sass_diff: build $n failed"; exit 2; }
    fn=$(cuobjdump -sass "$OUT/$n.cubin" | grep -o "_Z21k_concurrent_hops_dep[A-Za-z0-9_]*" | sort -u)
    [ "$(printf '%s
' "$fn" | grep -c .)" = 1 ] || { echo "sass_diff: need exactly one k_concurrent_hops_dep in $n, got: $fn"; exit 2; }
    echo "sass_diff: $n function $fn"
    cuobjdump -sass -fun "$fn" "$OUT/$n.cubin" | grep -E '^\s+/\*[0-9a-f]{4}\*/' | sed 's@/\*[0-9a-f]*\*/@@' > "$OUT/$n.sass"
    [ -s "$OUT/$n.sass" ] || { echo "sass_diff: no SASS for k_concurrent_hops_dep in $n"; exit 2; }
done
c=$(diff "$OUT/ref.sass" "$OUT/new.sass" | grep -c '^[<>]')
if [ "$c" = 0 ]; then echo "SASS k_concurrent_hops_dep: identical ($(wc -l < "$OUT/new.sass") lines)"; exit 0; fi
echo "SASS k_concurrent_hops_dep: DIFF $c lines"; exit 1
