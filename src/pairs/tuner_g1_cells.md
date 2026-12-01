# Tuner G1 cells (docs/prereg/TUNER_G1_2026-11-09.md): BE prefill_gateup cuBLASLt heuristic candidate 0..7 (--lt-algo, BE only) vs HP victim.
# Flags as d3_none_off/pairs4b + --mem-check 1. Run: PILOT_CELLS=tuner_g1_cells.md PILOT_CYCLES=6 PILOT_SCORER=tuner_g1_score.py
CELL g1_gemm512_lt0 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt1 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt2 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt3 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt4 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt5 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt6 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_lt7 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt0 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt1 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt2 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt3 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt4 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt5 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt6 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_lt7 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_ctl --mode pilot --hp gemm512 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gateup1_ctl --mode pilot --hp gateup1 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL g1_gemm512_default --mode pilot --hp gemm512 --be prefill_gateup --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
