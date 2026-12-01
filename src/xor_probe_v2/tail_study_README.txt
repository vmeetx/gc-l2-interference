tail_study.py — exactly what was computed

PURPOSE
Read-only descriptive study of the tail of the latency distribution on one run's cold axis.
No GMM, no k-means, no hash fit, no model fit. No row is excluded except the two named filters.

INPUT
<run_dir>/data.tsv, schema v3 (15 tab-separated columns, exact header required):
  run_id, axis, gpu_uuid, chunk, window, page4k, line, sm, warm_sm, rep, load_level, cycles,
  ran, smid_actual, seq
Loaded with pandas.read_csv(sep="\t", usecols=[...], dtype={...}, engine="c"). usecols omits
run_id, gpu_uuid, sm, warm_sm, load_level — "sm" is omitted DELIBERATELY: this study's `cell` is
keyed on smid_actual (what the kernel itself read), not `sm` (what the host asked for).

FILTERS (the only row exclusions anywhere in this script)
  1. axis == "cold"
  2. ran == 1
Each filter's drop count is printed and written to tail_study.json's "filter_counts".

DEFINITIONS (fixed)
  line  = (chunk, window, page4k, line)
  page  = (chunk, window, page4k)
  cell  = (smid_actual, line) = (smid_actual, chunk, window, page4k, line)
  lat   = cycles
  Cell median = median(lat) over ALL reps of that cell, no exclusion.
  Cell class  = "lo" if median < 657 else "hi".
  Ambiguous cell = |median - 657| <= 25.
  Hop bins (DESCRIPTIVE ONLY, never used to drop rows): lo<640, hi in [640,840], tail>840.

THRESHOLDS (every number used anywhere in this file; none chosen after looking at results)
  HOP_LO_MAX = 640
  HOP_HI_LO, HOP_HI_HI = 640, 840
  HOP_TAIL_MIN = 840
  CELL_MIDPOINT = 657          (midpoint of the pooled modes, ~566 and ~748)
  AMBIGUOUS_BAND = 25
  PERSIST_MIN_REPS = 8
  BURST_MULTIPLIER = 3
  SPLIT_HALF_MIN_REPS = 10
  SPLIT_HALF_FIRST_N = 5
  HIST_BIN_WIDTH = 20
  ADDITIVE_SHIFT_REFERENCE = 182   (comparison reference only, ~748-566; never a cutoff)
  LINE_AGREEMENT_N_LINES = 4

TESTS (all read-only; no fitting, no tuning)
  A. Pooled summary: 20-cycle histogram of lat; per-hop-bin count/share/mean; pooled tail rate;
     per-SM tail fraction (min/median/max/observed std across SMs vs the mean expected binomial
     std sqrt(p(1-p)/n_i), n_i = that SM's own row count).
  B. Persistence: cells with >= 8 reps. Dispersion index = Var(z_i) across qualifying cells,
     where z_i = (tail_proportion_i - p) / sqrt(p(1-p)/n_i) (p = pooled tail rate, n_i = that
     cell's own rep count — this handles varying n_i without requiring a single common n).
     ~1 under pure binomial chance; >1 = overdispersion (persistence/clumping).
     Lag-1 autocorrelation: all adjacent (tail_indicator[i], tail_indicator[i+1]) pairs, reps
     ordered by seq within each qualifying cell, pooled across cells into one Pearson r.
  C. Independence from side: tail rate among hops belonging to lo-classed cells vs hi-classed
     cells, two-proportion z-test (pooled-variance z, two-sided p-value via math.erfc, no scipy).
  D. Additive shift: 20-cycle histogram of lat restricted to TAIL hops (>840) only, split by the
     hop's cell's class (lo/hi); difference of the two means, reported against the 182-cycle
     reference gap (not tested against a threshold — just reported alongside it).
  E. Time and place: tail rate by seq decile (percentile rank of seq WITHIN each (smid_actual,
     rep) launch, bucketed 0-9); tail rate by chunk; tail rate by SM; burstiness = fraction of
     launches (smid_actual, rep pairs) whose own tail rate exceeds 3x the pooled tail rate.
  F. Line agreement within a page: for each (smid_actual, chunk, window, page4k) group with
     exactly 4 distinct lines, do all 4 lines' classes agree? Fraction reported against the
     chance level p_hi^4 + (1-p_hi)^4 under independent draws (p_hi = pooled fraction of CELLS,
     not hops, classed "hi"). This result is reported and acted on ONLY by stating, in the
     output, whether lines should be considered poolable elsewhere — no other test in this file
     actually pools lines, regardless of this result.
  G. Label stability: fraction of ambiguous cells; reps-per-cell (min/median/max); for cells with
     >= 10 reps, the fraction whose "first 5 reps" median-rule label disagrees with the "all reps"
     label (split-half check).

OUTPUT
  <outdir>/tail_study.md    plain-language top-line summary first, then every test's numbers,
                            every threshold used, and the filter counts.
  <outdir>/tail_study.json  the same numbers as structured JSON.

NOT COMPUTED
  No GMM. No k-means. No hash fit. No model fit. No row exclusion beyond the two named filters.
  No threshold anywhere in this file was chosen after looking at any result — see the Hamilton
  block in the prompt that specified this script (rejected alternative: cutting the tail at 840
  and refitting, which would have been chosen after seeing the histogram).

RUN
  python3 tail_study.py <run_dir> --outdir OUTDIR [--sample-sms N]
  --sample-sms N restricts to the first N distinct smid_actual values (sorted), for a quick first
  pass — memory and runtime on the real ~21M-row / ~2.5 GB file are UNVERIFIED from this machine.

WHAT WAS ACTUALLY RUN
  Tested locally against a small synthetic data.tsv with the exact schema-v3 header, generated by
  this repo's test machinery — NOT against any real run directory. The real exploration set
  (~/xor_v2_runs/fix_g6/cold_*/data.tsv) and the held-out set
  (~/xor_v2_runs/20261023_1841/gpu1_r*) are cluster paths not reachable from this machine; neither
  was read. See the chat response for the exact WRITTEN+RUN / WRITTEN-NOT-RUN breakdown.
