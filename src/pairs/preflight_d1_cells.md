# D1 preflight (run_gated.pbs, 29 Nov; organiser entry 29). Not a batch, never scored: one short D1 pilot on the picked GPU
# before any cell of a step with D1 cells. Flags as E1_p_gu1 (e1_cells.md:9): probe hp, D1 gateup1, duty 100.
CELL PF_p_gu1 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup1
