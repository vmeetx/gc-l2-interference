# PAIRS2 pilot base cells (docs/prereg/PAIRS2_pilot.md §8); pilot_cal.py appends the W and R cells (CTA counts from calibration).
CELL ctl_none --mode pilot --hp gemm512 --be none --hp-rotate-b 4 --reps 16 --persist-buf none
CELL t0_gateup1_B --mode t0 --be gateup1 --reps 8
