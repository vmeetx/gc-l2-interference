# SMOKE cells (prereg T1SMOKE). Never scored. Each plant carries only the switches its check needs.
CELL SMOKE_pass --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --blas lt --be stream48 --stop-mem device --clk-spin-a 1 --clk-burst 500 --nan-check 1 --reps 4
CELL SMOKE_plant_uuid --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --reps 4 --plant uuid
CELL SMOKE_plant_nan_before --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --nan-check 1 --reps 4 --plant nan_before
CELL SMOKE_plant_nan_after --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --nan-check 1 --reps 4 --plant nan_after
CELL SMOKE_plant_refill --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --nan-check 1 --reps 4 --plant refill
CELL SMOKE_plant_spin_smid --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --clk-spin-a 1 --clk-burst 500 --reps 4 --plant spin_smid
CELL SMOKE_plant_spin_starve --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --clk-spin-a 1 --clk-burst 500 --reps 4 --plant spin_starve
CELL SMOKE_plant_mapped_reads --mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none --be stream48 --stop-mem device --reps 4 --plant mapped_reads
