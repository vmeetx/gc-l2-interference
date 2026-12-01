# T1 cells (prereg T1). P1 = gemm512 on A (40 SMs); neighbours on B (92 SMs). 16 blocks/process (8 solo, 8 co).
CELL T1_solo_spin0 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be none --clk-spin-a 0 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_solo_spin1 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be none --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_stream_spin1 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_d1_spin0 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be gateup1 --clk-spin-a 0 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_d1_spin1 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be gateup1 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_fma_spin1 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be fma --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_g8k_spin1 --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be gemm8192 --duty 100 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16
CELL T1_cold_log --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be none --clk-spin-a 0 --cold-start 10 --reps 4
