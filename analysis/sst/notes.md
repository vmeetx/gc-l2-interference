# EXPLORATORY notes (SST)
- clk_dep kernels.cuh:28; clk_use after ~63
- k_concurrent_hops kernels.cuh:217; _dep after it
- k_residency kernels_new.cuh:208; _dep after it
- call sites pairs.cu:490,869,874,1348,1634,1635 (now _dep)
- build: README.md:26

## Next
- k_concurrent_hops (old) did NOT lose latency: one-hop SHIFT (hop k stall lands in interval k+1; hop 0 has no load; only the last hop is lost). Only k_residency never timed its buf load (card S1, S2).
- F4 stop-mem device: g_stop_dev + cuMemsetD32Async on g_stop_st (pairs.cu ~be_start/be_stop); stop_lat_ns column
- F5 twins: setup_be small/large branch with --twin-sizes; meta twin_solo
- F6 pad: main(), before g.M.alloc (after make_partitions/measure_smids: those allocate first)
- results.csv: stop_lat_ns, pad_mib appended after note
- F7 GEMM grid / gemm CTA-0 smid: not observable without CUPTI (logged as such)
- 3 new-flag fake-test cases deferred to STOP C (need --plan sst in runner)
- SCOPE CUT 2026-11-06: P1-P3, F6 (pad removed), T7 dropped; T4 descriptive; T2 N in {1,8448}
- --chase-pollers N: k_stressor_na pollers/relay (kernels.cuh), g_relay (pairs.cu ~559); hot ignores N
- Next: batch 2 ld.global.cs co-runner vs access-policy window (pegainfer 24.2->22.3 ms prior)
- Next: real hp kinds FDTD3d, vLLM RMSNorm/fused-add, short-context paged decode
- Next: SM-set choice for A (GPC-aligned vs interleaved), one exploratory cell pair
- Next: replicate key cells (and placement / T7) on a second GPU and node
- Next: GEMM grid / CTA-0 smid via CUPTI
- Batch 2 (do not build): C2 twins must be matched on L2 rate, cold-profile DRAM bandwidth (footprint / launch duration,
  via launch length) and zero throttle (F194)
