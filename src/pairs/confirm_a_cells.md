# CONFIRM job A (docs/prereg/CONFIRM_2026-11-09.md): split 40/92, 6 victims x BE prefill_gateup --lt-algo 0..7 + control (54 cells).
# GEMM victims: d3_none_off flags; copy64/fma: --hp-rotate-b 1, no --persist-buf (pilot check); fma --fma-iters 100000.
CELL ca_gateup1_lt0 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt1 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt2 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt3 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt4 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt5 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt6 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_lt7 --mode pilot --hp gateup1 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gateup1_ctl --mode pilot --hp gateup1 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt0 --mode pilot --hp down1 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt1 --mode pilot --hp down1 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt2 --mode pilot --hp down1 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt3 --mode pilot --hp down1 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt4 --mode pilot --hp down1 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt5 --mode pilot --hp down1 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt6 --mode pilot --hp down1 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_lt7 --mode pilot --hp down1 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_down1_ctl --mode pilot --hp down1 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt0 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt1 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt2 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt3 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt4 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt5 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt6 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_lt7 --mode pilot --hp gemm512 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_gemm512_ctl --mode pilot --hp gemm512 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt0 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt1 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt2 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt3 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt4 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt5 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt6 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_lt7 --mode pilot --hp prefill_gateup --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_prefill_gateup_ctl --mode pilot --hp prefill_gateup --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ca_copy64_lt0 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt1 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt2 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt3 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt4 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt5 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt6 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_lt7 --mode pilot --hp copy64 --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_copy64_ctl --mode pilot --hp copy64 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL ca_fma_lt0 --mode pilot --hp fma --be prefill_gateup --lt-algo 0 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt1 --mode pilot --hp fma --be prefill_gateup --lt-algo 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt2 --mode pilot --hp fma --be prefill_gateup --lt-algo 2 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt3 --mode pilot --hp fma --be prefill_gateup --lt-algo 3 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt4 --mode pilot --hp fma --be prefill_gateup --lt-algo 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt5 --mode pilot --hp fma --be prefill_gateup --lt-algo 5 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt6 --mode pilot --hp fma --be prefill_gateup --lt-algo 6 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_lt7 --mode pilot --hp fma --be prefill_gateup --lt-algo 7 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
CELL ca_fma_ctl --mode pilot --hp fma --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --fma-iters 100000
