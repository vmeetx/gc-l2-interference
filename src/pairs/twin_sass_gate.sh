#!/usr/bin/env bash
# twin_sass_gate.sh SASS_FILE | --selftest — MECH Step 2 SASS gate for k_twin<VEC,U,MODE> (twin.cuh).
# For every instance in `cuobjdump -sass` output: the weight loads (ld.global.cg -> LDG.E[.64|.128].STRONG.GPU) number exactly
# U and all have VEC's width (16 B .128, 8 B .64, 4 B no suffix); gemv (MODE 0) has exactly one other load, the x staging
# LDG.E.U16.CONSTANT; stream (MODE 1) has none; no register spills (LDL/STL: local-memory traffic breaks the bytes model).
# All 26 instances (VEC 4/8/16 x U 1/2/4/8 x MODE 0/1, plus VEC 16 U 16 x MODE 0/1) must be present.
# ORDER (info, does not fail the gate; MECHX2b makes it a rule): exact if the first instruction reading any weight-load
# destination register comes after the U-th weight LDG, else upper_bound (C x T x U x VEC overstates bytes in flight).
# Same rule as scratch/tw_loop.sh. Prints one TWIN_SASS line per instance, then one TWIN_ORDER_UPPER line listing the
# upper_bound instances as v.u.m (compare with `pairs --twin-bif-list`); exit 0 iff all pass, else 1 with "TWIN_SASS_GATE FAIL".
# Only one weight-load block per instance is expected (#pragma unroll 1 on the row and iteration loops, twin.cuh).
set -u -o pipefail
gate() {
    awk '
    function flush() {
        if (fn == "") return
        want = (v == 16 ? ".128" : v == 8 ? ".64" : "")
        ok = (nw == u && badw == 0 && other == (m == 0 ? 1 : 0) && spill == 0)
        ord = (use > last ? "exact" : "upper_bound")
        printf "TWIN_SASS %s vec=%d unroll=%d mode=%s weight_ldg=%d (want %d, width LDG.E%s) bad_width=%d other_ldg=%d spill=%d order=%s lastLDG_idx=%d first_use_idx=%d\n", \
               ok ? "PASS" : "FAIL", v, u, m ? "stream" : "gemv", nw, u, want, badw, other, spill, ord, last, use
        if (!ok) bad++
        if (ord == "upper_bound") ub = ub " " v "." u "." m
        seen[v "_" u "_" m] = 1; fn = ""
    }
    /Function : _Z6k_twinILi[0-9]+ELi[0-9]+ELi[01]E/ {
        flush(); fn = $0; s = $0; sub(/.*_Z6k_twinILi/, "", s); split(s, a, /ELi|E/); v = a[1] + 0; u = a[2] + 0; m = a[3] + 0
        nw = 0; badw = 0; other = 0; spill = 0; i = 0; last = -1; use = -1; delete dst; next
    }
    /Function :/ { flush(); next }
    fn != "" && /^ +\/\*[0-9a-f]+\*\// {
        i++
        if (/LDL|STL/) spill++
        if (match($0, /LDG\.E(\.[0-9]+)?\.STRONG\.GPU +R[0-9]+/)) {
            nw++; t = substr($0, RSTART, RLENGTH); w = t; sub(/^LDG\.E/, "", w); sub(/\.STRONG\.GPU.*$/, "", w)
            if (w != (v == 16 ? ".128" : v == 8 ? ".64" : "")) badw++
            if (nw <= u) { r = t; sub(/.* R/, "", r); dst[r + 0] = 1; if (nw == u) last = i }
            next
        }
        if (/LDG/) { other++; next }
        if (nw > 0 && use < 0) {
            line = $0; sub(/^[^;]*[A-Z0-9.]+ +R[0-9]+, */, "", line)   # operands after the destination
            while (match(line, /R[0-9]+/)) { r = substr(line, RSTART + 1, RLENGTH - 1) + 0; for (d in dst) if (r >= d + 0 && r < d + 4) { use = i; break }; if (use >= 0) break; line = substr(line, RSTART + RLENGTH) }
        }
    }
    END {
        flush()
        split("4 8 16", V, " "); split("1 2 4 8", U, " ")
        for (i = 1; i <= 3; i++) for (j = 1; j <= 4; j++) for (k = 0; k <= 1; k++)
            if (!((V[i] "_" U[j] "_" k) in seen)) { printf "TWIN_SASS FAIL vec=%s unroll=%s mode=%d missing\n", V[i], U[j], k; bad++ }
        for (k = 0; k <= 1; k++) if (!(("16_16_" k) in seen)) { printf "TWIN_SASS FAIL vec=16 unroll=16 mode=%d missing\n", k; bad++ }
        print "TWIN_ORDER_UPPER" ub
        print (bad ? "TWIN_SASS_GATE FAIL " bad : "TWIN_SASS_GATE PASS 26 instances")
        exit bad ? 1 : 0
    }' "$1"
}
fake() {   # fake OUT [skip_inst] [extra_ldg_inst] [narrow_inst] [early_use_inst] [spill_inst]: synthetic cuobjdump text, 26 instances
    local o=$1 skip=${2:-} extra=${3:-} narrow=${4:-} early=${5:-} spl=${6:-} v u m k wd us
    : > "$o"
    for v in 4 8 16; do for u in 1 2 4 8 16; do for m in 0 1; do
        [ "$u" = 16 ] && [ "$v" != 16 ] && continue
        [ "$v.$u.$m" = "$skip" ] && continue
        echo "		Function : _Z6k_twinILi${v}ELi${u}ELi${m}EEvPK13__nv_bfloat16S2_PfPjiiPy" >> "$o"
        [ "$m" = 0 ] && echo "        /*0090*/                   LDG.E.U16.CONSTANT R4, desc[UR4][R2.64] ;" >> "$o"
        wd=$([ "$v" = 16 ] && echo .128 || { [ "$v" = 8 ] && echo .64; })
        [ "$v.$u.$m" = "$narrow" ] && wd=.64
        [ "$v.$u.$m" = "$spl" ] && echo "        /*0100*/                   STL [R1], R30 ;" >> "$o"
        for ((k = 0; k < u; k++)); do
            echo "        /*0400*/                   LDG.E$wd.STRONG.GPU R$((8 + 4 * k)), desc[UR4][R6.64] ;" >> "$o"
            [ "$v.$u.$m" = "$early" ] && [ "$k" = 0 ] && [ "$u" -gt 1 ] && echo "        /*0410*/                   LOP3.LUT R90, R8, R91, RZ, 0x3c, !PT ;" >> "$o"
        done
        [ "$v.$u.$m" = "$extra" ] && echo "        /*0500*/                   LDG.E$wd.STRONG.GPU R99, desc[UR4][R6.64+0x200] ;" >> "$o"
        us=$([ "$m" = 0 ] && echo "FFMA R70, R8, R71, R70 ;" || echo "LOP3.LUT R70, R8, R70, RZ, 0x3c, !PT ;")
        echo "        /*0580*/                   $us" >> "$o"
        echo "        /*0600*/                   EXIT ;" >> "$o"
    done; done; done
    echo "		Function : _Z7k_otherPv" >> "$o"; echo "        /*0000*/                   LDG.E.128 R0, desc[UR4][R2.64] ;" >> "$o"
}
if [ "${1:-}" = "--selftest" ]; then
    T=$(mktemp -d); bad=0
    st() {   # st NAME WANT_RC WANT_UPPER_LIST fake-args...
        local n=$1 w=$2 wu=$3; shift 3; fake "$T/s" "$@"; gate "$T/s" > "$T/o" 2>&1; local rc=$? gu
        gu=$(sed -n 's/^TWIN_ORDER_UPPER *//p' "$T/o")
        if [ "$rc" = "$w" ] && [ "$gu" = "$wu" ]; then echo "PASS twin_sass_gate selftest: $n (rc=$rc upper='$gu')"
        else echo "FAIL twin_sass_gate selftest: $n rc=$rc want $w upper='$gu' want '$wu'"; cat "$T/o"; bad=1; fi
    }
    st "26 correct instances, all exact" 0 ""
    st "instance missing" 1 "" 16.4.0
    st "U16 instance missing" 1 "" 16.16.1
    st "extra weight load (unroll took 5)" 1 "" "" 16.4.1
    st "16 B requested, 8 B emitted" 1 "" "" "" 16.2.0
    st "consumer before the U-th LDG -> order upper_bound (info, rc 0)" 0 "16.8.0" "" "" "" 16.8.0
    st "register spill (STL) fails" 1 "" "" "" "" "" 16.16.0
    rm -rf "$T"
    [ $bad = 0 ] && echo "TWIN_SASS_GATE SELFTEST PASS" || echo "TWIN_SASS_GATE SELFTEST FAIL"
    exit $bad
fi
[ -s "${1:-}" ] || { echo "usage: twin_sass_gate.sh SASS_FILE | --selftest" >&2; exit 2; }
gate "$1"
