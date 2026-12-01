#!/bin/bash
# deploy.sh BASE COMMIT REF (cluster side): build the flat PAIRS2 pilot deploy dir and preflight it. Prints READY or FAIL <step>.
#   BASE/pairs2_<COMMIT>.tgz made on the laptop with:
#       git archive -o pairs2_<COMMIT>.tgz <COMMIT> src/pairs analysis/pairs2 tools/deploy.sh
#   REF = the 6c22a36 reference for sass_diff, EITHER
#       a tarball of the full tree (e.g. ~/w50/sst_6c22a36.tgz): extracted, the dir holding src/pairs/pairs.cu is used; OR
#       a directory (e.g. ~/w50/ref6tmp/src/pairs) that holds pairs.cu directly.
#   Either way the reference dir must hold exactly the 13 files of src/pairs at 6c22a36 (git ls-tree 6c22a36 src/pairs).
# Then: cd BASE && qsub run_pilot.pbs
BASE=${1:?usage: deploy.sh BASE COMMIT REF}; COMMIT=${2:?usage: deploy.sh BASE COMMIT REF}; REF=${3:?usage: deploy.sh BASE COMMIT REF}
fail() { echo "FAIL $1"; exit 1; }
REF=$(realpath -m "$REF")
cd "$BASE" 2>/dev/null || fail "cd $BASE"
BASE=$(pwd -P)
[ -f "pairs2_$COMMIT.tgz" ] || fail "missing pairs2_$COMMIT.tgz"
rm -rf "$BASE/x_$COMMIT" "$BASE/x_ref" "$BASE/ref_6c22a36" && mkdir -p "$BASE/x_$COMMIT" "$BASE/x_ref" "$BASE/ref_6c22a36" || fail "mkdir"
tar -xzf "pairs2_$COMMIT.tgz" -C "$BASE/x_$COMMIT" || fail "extract pairs2_$COMMIT.tgz"
if [ -d "$REF" ]; then RD=$REF
elif [ -f "$REF" ]; then
    tar -xzf "$REF" -C "$BASE/x_ref" || fail "extract $REF"
    RD=$(dirname "$(find "$BASE/x_ref" -path '*src/pairs/pairs.cu' | head -1)")
else fail "reference $REF is neither a tarball nor a directory"; fi
[ -f "$RD/pairs.cu" ] || fail "no pairs.cu in reference ($RD)"
nref=$(find "$RD" -maxdepth 1 -type f | wc -l)
[ "$nref" = 13 ] || fail "reference $RD holds $nref files, expected 13"
cp "$RD"/* "$BASE/ref_6c22a36/" || fail "copy reference"
cp "$BASE/x_$COMMIT"/src/pairs/* "$BASE/" || fail "flat-copy src/pairs"
cp "$BASE/x_$COMMIT"/analysis/pairs2/pilot_score.py "$BASE/" || fail "flat-copy pilot_score.py"
mkdir -p "$BASE/fixtures" && cp "$BASE/x_$COMMIT"/analysis/pairs2/fixtures/* "$BASE/fixtures/" || fail "flat-copy fixtures"
(cd "$BASE/x_$COMMIT/analysis/pairs2" && sha256sum -c SHA256SUMS > /dev/null) || fail "SHA256SUMS"
if [ -d "$BASE/x_$COMMIT/analysis/pairs4" ]; then   # PAIRS4 (archive includes analysis/pairs4 docs/prereg/PAIRS4_2026-11-08.md)
    cp "$BASE/x_$COMMIT"/analysis/pairs4/pairs4_score.py "$BASE/" && cp "$BASE/x_$COMMIT"/analysis/pairs4/fixtures/* "$BASE/fixtures/" || fail "flat-copy pairs4"
    (cd "$BASE/x_$COMMIT" && sha256sum -c analysis/pairs4/SHA256SUMS > /dev/null) || fail "pairs4 SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/t1" ]; then   # T1 (archive includes analysis/t1 docs/prereg/T1_2026-11-28.md)
    cp "$BASE/x_$COMMIT"/analysis/t1/t1_score.py "$BASE/x_$COMMIT"/analysis/t1/smoke_check.py "$BASE/" || fail "flat-copy t1"
    (cd "$BASE/x_$COMMIT/analysis/t1" && sha256sum -c SHA256SUMS > /dev/null) || fail "t1 SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/t2" ]; then   # T2 (archive includes analysis/t2 analysis/rw analysis/pairs4 docs/prereg/T2_2026-11-28.md)
    cp "$BASE/x_$COMMIT"/analysis/t2/t2_score.py "$BASE/" || fail "flat-copy t2"
    (cd "$BASE/x_$COMMIT/analysis/t2" && sha256sum -c SHA256SUMS > /dev/null) || fail "t2 SHA256SUMS"
    cp "$BASE/x_$COMMIT"/analysis/rw/rw_score.py "$BASE/" || fail "flat-copy rw_score (t2_score imports it)"
    (cd "$BASE/x_$COMMIT" && sha256sum -c analysis/rw/SHA256SUMS > /dev/null) || fail "rw SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/repro" ]; then   # REPRO_RW (needs analysis/t2 analysis/rw analysis/pairs4 in the archive too)
    cp "$BASE/x_$COMMIT"/analysis/repro/repro_score.py "$BASE/" || fail "flat-copy repro"
    (cd "$BASE/x_$COMMIT/analysis/repro" && sha256sum -c SHA256SUMS > /dev/null) || fail "repro SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/diag" ]; then   # D1 preflight gate (run_gated.pbs) + DIAG_D1 summary: d1_busy.py flat
    cp "$BASE/x_$COMMIT"/analysis/diag/d1_busy.py "$BASE/" || fail "flat-copy diag"
    (cd "$BASE/x_$COMMIT/analysis/diag" && sha256sum -c SHA256SUMS > /dev/null) || fail "diag SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/mechc" ]; then   # MECHC (needs analysis/mechx analysis/t2 analysis/rw analysis/pairs4 too)
    cp "$BASE/x_$COMMIT"/analysis/mechc/mechc_score.py "$BASE/x_$COMMIT"/analysis/mechx/mechx_explore.py "$BASE/" || fail "flat-copy mechc"
    (cd "$BASE/x_$COMMIT/analysis/mechc" && sha256sum -c SHA256SUMS > /dev/null) || fail "mechc SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/mechc2" ]; then   # MECHC2 (needs analysis/window analysis/e1 analysis/mechx analysis/t2 analysis/rw analysis/pairs4 too)
    cp "$BASE/x_$COMMIT"/analysis/mechc2/mechc2_score.py "$BASE/x_$COMMIT"/analysis/window/window_bw.py "$BASE/x_$COMMIT"/analysis/e1/e1_score.py \
       "$BASE/x_$COMMIT"/analysis/mechx/mechx_explore.py "$BASE/" || fail "flat-copy mechc2"
    (cd "$BASE/x_$COMMIT/analysis/mechc2" && sha256sum -c SHA256SUMS > /dev/null) || fail "mechc2 SHA256SUMS"
    (cd "$BASE/x_$COMMIT/analysis/window" && sha256sum -c SHA256SUMS > /dev/null) || fail "window SHA256SUMS"
    (cd "$BASE/x_$COMMIT/analysis/e1" && sha256sum -c SHA256SUMS > /dev/null) || fail "e1 SHA256SUMS (window_bw imports e1_score)"
fi
if [ -d "$BASE/x_$COMMIT/analysis/e1" ]; then   # E1 (needs analysis/t2 analysis/rw analysis/pairs4 in the archive too)
    cp "$BASE/x_$COMMIT"/analysis/e1/e1_score.py "$BASE/" || fail "flat-copy e1"
    (cd "$BASE/x_$COMMIT/analysis/e1" && sha256sum -c SHA256SUMS > /dev/null) || fail "e1 SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/mechx" ]; then   # MECHX EXPLORATORY (no verdict; needs analysis/t2 analysis/rw analysis/pairs4 too)
    cp "$BASE/x_$COMMIT"/analysis/mechx/mechx_explore.py "$BASE/" || fail "flat-copy mechx"
    (cd "$BASE/x_$COMMIT/analysis/mechx" && sha256sum -c SHA256SUMS > /dev/null) || fail "mechx SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/tuner" ]; then   # tuner G1 (archive includes analysis/tuner docs/prereg/TUNER_G1_2026-11-09.md)
    cp "$BASE/x_$COMMIT"/analysis/tuner/tuner_g1_score.py "$BASE/" || fail "flat-copy tuner"
    [ -f "$BASE/x_$COMMIT/analysis/tuner/confirm_score.py" ] && { cp "$BASE/x_$COMMIT"/analysis/tuner/confirm_score.py "$BASE/" || fail "flat-copy confirm"; }   # CONFIRM
    if [ -f "$BASE/x_$COMMIT/analysis/tuner/bwmeter_score.py" ]; then   # BWMETER
        mkdir -p "$BASE/fixtures" && cp "$BASE/x_$COMMIT"/analysis/tuner/bwmeter_score.py "$BASE/" && cp "$BASE/x_$COMMIT"/analysis/tuner/fixtures/* "$BASE/fixtures/" || fail "flat-copy bwmeter"
    fi
    (cd "$BASE/x_$COMMIT" && sha256sum -c analysis/tuner/SHA256SUMS > /dev/null) || fail "tuner SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/rw" ]; then   # RW/GAP (archive includes analysis/rw docs/prereg/RW_2026-11-09.md)
    cp "$BASE/x_$COMMIT"/analysis/rw/rw_score.py "$BASE/x_$COMMIT"/analysis/rw/rw_cells.md "$BASE/" || fail "flat-copy rw"
    { cp "$BASE/x_$COMMIT"/analysis/pairs4/pairs4_score.py "$BASE/" && mkdir -p "$BASE/fixtures" && cp "$BASE/x_$COMMIT"/analysis/pairs4/fixtures/* "$BASE/fixtures/"; }         || fail "rw_score.py needs analysis/pairs4 (pairs4_score.py + fixtures) in the archive"
    (cd "$BASE/x_$COMMIT" && sha256sum -c analysis/rw/SHA256SUMS > /dev/null) || fail "rw SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/mech" ]; then   # MECH (archive includes analysis/mech docs/prereg/MECH_2026-11-10.md tools/name_gemv.sh)
    cp "$BASE/x_$COMMIT"/analysis/mech/mech_score.py "$BASE/x_$COMMIT"/analysis/mech/mech_feas.py "$BASE/x_$COMMIT"/analysis/mech/mech_cells.md        "$BASE/x_$COMMIT"/tools/name_gemv.sh "$BASE/" || fail "flat-copy mech"
    { cp "$BASE/x_$COMMIT"/analysis/pairs4/pairs4_score.py "$BASE/" && mkdir -p "$BASE/fixtures" && cp "$BASE/x_$COMMIT"/analysis/pairs4/fixtures/* "$BASE/fixtures/"; }         || fail "mech_score.py needs analysis/pairs4 (pairs4_score.py + fixtures) in the archive"
    (cd "$BASE/x_$COMMIT" && sha256sum -c analysis/mech/SHA256SUMS > /dev/null) || fail "mech SHA256SUMS"
fi
if [ -d "$BASE/x_$COMMIT/analysis/r1r3" ]; then   # R1R3 (Veer 25 Nov): job-time pilot scorer of 8416cda, byte copy of 2274522:analysis/pairs2/pilot_score.py (sha256 467cd4e1...)
    cp "$BASE/x_$COMMIT"/analysis/r1r3/pilot_score_8416cda.py "$BASE/" || fail "flat-copy r1r3"
    (cd "$BASE/x_$COMMIT/analysis/r1r3" && sha256sum -c SHA256SUMS > /dev/null) || fail "r1r3 SHA256SUMS"
fi
echo "$COMMIT" > "$BASE/COMMIT"
export TMPDIR=$BASE/tmp PAIRS_RUNS_ROOT=$BASE/runs; mkdir -p "$TMPDIR"   # as run_pilot.pbs sets them
STAMP=$(date +%Y%m%d_%H%M)
bash "$BASE/check_paths.sh" "$BASE" "$COMMIT" "$BASE/run_pilot.pbs" "$BASE/pilot_score.py" "$BASE/runs/pilot_gpu01_$STAMP" > "$BASE/deploy_check_paths.txt" 2>&1 \
    || fail "check_paths (see deploy_check_paths.txt)"
command -v module > /dev/null 2>&1 || { [ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh; }
command -v nvcc > /dev/null 2>&1 || module load cuda/12.8 > /dev/null 2>&1 || fail "module load cuda/12.8"
bash "$BASE/sass_diff.sh" "$BASE" "$BASE/ref_6c22a36" "$BASE/sass" > "$BASE/deploy_sass_diff.txt" 2>&1 || fail "sass_diff (see deploy_sass_diff.txt)"
python3 "$BASE/pilot_score.py" --selftest > "$BASE/deploy_selftest.txt" 2>&1 || fail "pilot_score --selftest"
echo "READY $BASE commit=$COMMIT ref=$RD"
