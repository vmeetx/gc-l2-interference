# analysis/: host-side analysis

Everything here reads run output and prints numbers. Nothing touches a GPU, and nothing writes
outside its documented output file. Python scripts use the standard library and numpy only and run
from any working directory: paths resolve relative to the repository.

## Classification conventions (shared)

- **Hop latency:** `lat_cyc_raw` in `evict_curve.csv`, SM cycles. Hop 0 is excluded from rates.
- **Miss:** latency above the L2/HBM threshold. `analyze_curve.py` resolves it per file from the
  latency valley; the cluster `an_*.py` scripts use a fixed 540 cycles.
- **Stall:** latency above 5000 cycles. Stalls are dropped from rates and reported separately.
- **W50:** linear interpolation of the first upward 0.5 crossing of eviction rate versus stressor MiB.

## Scripts

| Script | Input | Purpose |
|---|---|---|
| `h100_verify/analyze_curve.py` | one `evict_curve.csv` | Per-file W50 (raw and normalised, logistic fit). Imported by most scripts below |
| `h100_verify/verify_w50.py` | `results/h100_verify/cluster_pull_20261018/` | Accuracy checks A–J on the W50 numbers; reference output in `results/h100_verify/verify_w50_output.txt` |
| `h100_verify/make_warm_delta_tsv.py` | same | Per-run table: warm_delta, floors, W50 → `warm_delta_by_run.tsv` |
| `h100_verify/analyze_smoke.py` | round-7 `smoke_*/out/` | Per-process regime (A/B), giant stalls, SM sets |
| `h100_verify/analyze_round8.py` | round-8 batch | Pre-registered readouts (B2, B3, head-start check) |
| `h100_verify/postflight.py` | one run directory | Completeness and sanity checks on output files |
| `h100_verify/g02deep.py` | `~/w50/g02*` (cluster) | Full-data report for the g02 overnight batch |
| `h100_verify/xor_quick.py` | xor-probe `data.tsv` | Exploratory address-hash readout. Not a confirmation |
| `w50_place/timealign.py` | curve CSVs | F106 time alignment (giant stalls versus timed window) |
| `w50_place/step_b_analysis.py` | curve CSVs | F18 diagnosis on the 25 old curves |
| `w50_place/master_triage.py` | curve CSVs | Round-2 placement-labeler triage |
| `w50_place/blockhash.py` | curve CSVs | Detects 4 KiB blocks shared between files (provenance check) |
| `w50_place/reconstruct_chain.py` | n_elems | glibc `rand()` chain rebuild. **Known defect:** starts from a fresh `srand(1)`, which is not the W50 victim's state (about 6.7×10⁸ draws come first). Use `predict_chain_hash.cpp` or the run's own `victim_path.u32` |
| `w50_place/map_stalls_to_pages.py` | chain + stall hops | Maps stall hops to pages. Inherits the defect above |
| `w50_place/predict_chain_hash.cpp` | V, seed | Replays every r6 `rand()` draw and predicts `victim_path.u32` (expected `89ac2cae` at V = 20). Host C++, not yet compiled |
| `burst_analyze.py` | two_chase burst TSVs | Burst analysis for the archived two_chase tool |
| `cluster/make_an.sh` | — | Writes the seven read-only `an_*.py` scripts to `~/w50/an/` on the cluster (sha256 `e434a829…`) |

## Cluster scripts written by `make_an.sh`

| Script | Readout |
|---|---|
| `an_w50.py` | Eviction and W50 per arm (s / d / h) and victim size |
| `an_hist.py` | Latency class shares (local L2, remote L2, near HBM, far HBM) |
| `an_home.py` | Near/far home stability per hop, per-home W50, first-level replicas |
| `an_tail.py` | F24 ≥ 900-cycle tail and the s-arm fixed slow set |
| `an_r6.py` | Rate effect at matched eviction (s versus h-G) |
| `an_vsweep.py` | W50 versus victim size V (F22) |
| `an_state.py` | Per-process hi/lo warm_delta state (F18 class) |

Usage: `python3 -I ~/w50/an/<script> ROOT [ROOT…] [--match REGEX] [--all]`.
