# Tier A: the six d3 CELL lines restored verbatim from 8416cda:src/pairs/pilot_cells.md:2-7 (83e7f82 removed them)
CELL d3_none_off --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none
CELL d3_A_off --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf A --persist-mib 4
CELL d3_placebo_off --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf placebo --persist-mib 4
CELL d3_none_str --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --be-window streaming
CELL d3_A_str --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf A --persist-mib 4 --be-window streaming
CELL d3_placebo_str --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf placebo --persist-mib 4 --be-window streaming
