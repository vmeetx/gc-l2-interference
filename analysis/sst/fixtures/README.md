# sst_score.py selftest fixture
summary_rows.csv: header = pairs.cu kCols (slowdown col 13, slowdown_clockcorr col 50); one co row + one
summary row for a sens, a real and a matched cell, laid out like the smoke batch (job 45778,
runs/sstsmoke_gpu01_g7_20261106_1900): slowdown only on the summary row.
Provenance: sens_copy16_none slowdown -0.00442 is the smoke value quoted in the fix round. The smoke dir
is not on the dev machine, so the real/matched values (0.0731; 0.2150/0.2118) are INFERRED placeholders
and real_copy16_gateup1 leaves slowdown_clockcorr empty to exercise the fallback to slowdown. Replace
these with rows copied from the smoke dir and rehash sst_score.py's SHA256SUMS entry only if the scorer changes.
