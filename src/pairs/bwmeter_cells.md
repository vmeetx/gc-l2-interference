# BWMETER cells (docs/prereg/BWMETER_2026-11-09.md): HP copy probes copy16 (2x16 MB, L2-fit) and copy64 (2x64 MB, HBM).
# (a) BE stream256 at gcd-safe --be-ctas (8*ctas divides n_wt=2^17 -> r=1) for calibration; (b) BE prefill_gateup --lt-algo 0..7; (c) BE none.
# Run: PILOT_CELLS=bwmeter_cells.md PILOT_CYCLES=6 PILOT_SCORER=bwmeter_score.py (bwmeter_score.py also takes the G1 batch dir; see prereg).
CELL bw_copy16_s256c64 --mode pilot --hp copy16 --be stream256 --be-ctas 64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_s256c128 --mode pilot --hp copy16 --be stream256 --be-ctas 128 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_s256c256 --mode pilot --hp copy16 --be stream256 --be-ctas 256 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_s256c512 --mode pilot --hp copy16 --be stream256 --be-ctas 512 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt0 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt1 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt2 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt3 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt4 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt5 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt6 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_lt7 --mode pilot --hp copy16 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy16_ctl --mode pilot --hp copy16 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_s256c64 --mode pilot --hp copy64 --be stream256 --be-ctas 64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_s256c128 --mode pilot --hp copy64 --be stream256 --be-ctas 128 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_s256c256 --mode pilot --hp copy64 --be stream256 --be-ctas 256 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_s256c512 --mode pilot --hp copy64 --be stream256 --be-ctas 512 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt0 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt1 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt2 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt3 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt4 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt5 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt6 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_lt7 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL bw_copy64_ctl --mode pilot --hp copy64 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
