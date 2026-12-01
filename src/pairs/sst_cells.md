# SST cell list (docs/prereg/SST_2026-11-06.md). run_pairs.sh --plan sst reads the CELL lines.
# Gates (run in cycle 1 by the runner, as in PAIRS1):
CELL gate_cublas --mode gate_cublas
CELL gate_isolation --mode gate_isolation
CELL gate_primary --mode gate_primary
CELL footprint_sweep --mode footprint_sweep
# T1 confinement (fma hp) + POS (be on the ALL-SM context)
CELL sens_fma_none --mode sens --hp fma --be none
CELL real_fma_gateup1 --mode real --hp fma --be gateup1 --persist off
CELL real_fma_down16 --mode real --hp fma --be down16 --persist off
CELL sens_fma_stream48 --mode sens --hp fma --be stream48
CELL real_fma_gateup1_allctx --mode real --hp fma --be gateup1 --persist off --be-ctx all
# T2 polling (atomics off, grid b) + NEG none + POS original chase (66x128, atomics hot)
CELL sens_copy16_none --mode sens --hp copy16 --be none
CELL sens_gemm512_none --mode sens --hp gemm512 --be none
CELL sens_copy16_chase100_host_n1 --mode sens --hp copy16 --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_copy16_chase100_host_n8448 --mode sens --hp copy16 --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 8448
CELL sens_copy16_chase100_device_n1 --mode sens --hp copy16 --be chase100 --stop-mem device --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_copy16_chase100_device_n8448 --mode sens --hp copy16 --be chase100 --stop-mem device --chase-grid b --chase-atomics off --chase-pollers 8448
CELL sens_gemm512_chase100_host_n1 --mode sens --hp gemm512 --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_gemm512_chase100_host_n8448 --mode sens --hp gemm512 --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 8448
CELL sens_gemm512_chase100_device_n1 --mode sens --hp gemm512 --be chase100 --stop-mem device --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_gemm512_chase100_device_n8448 --mode sens --hp gemm512 --be chase100 --stop-mem device --chase-grid b --chase-atomics off --chase-pollers 8448
CELL sens_fma_chase100_host_n1 --mode sens --hp fma --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_fma_chase100_device_n1 --mode sens --hp fma --be chase100 --stop-mem device --chase-grid b --chase-atomics off --chase-pollers 1
CELL sens_gemm512_chase100_host_n1_bo10us --mode sens --hp gemm512 --be chase100 --stop-mem host --chase-grid b --chase-atomics off --chase-pollers 1 --chase-backoff-ns 10000
CELL sens_copy16_chase100_hot_host --mode sens --hp copy16 --be chase100 --stop-mem host
CELL sens_copy16_chase100_hot_device --mode sens --hp copy16 --be chase100 --stop-mem device
# T3 fixed-sampler ladder + POS-eviction (2xL2 streamer before the walk); stream2 = POS-latency-only; T4 descriptive
CELL sampler_none --mode sampler --be none
CELL sampler_stream2 --mode sampler --be stream2
CELL sampler_chase100_device_off --mode sampler --be chase100 --stop-mem device --chase-grid b --chase-atomics off
CELL sampler_stream100_pre --mode sampler --be stream100 --pre-evict 1
CELL sampler_gateup1 --mode sampler --be gateup1
# T5 twins unthrottled (16/40) + NEG 16/16 + POS 16/96
CELL matched_copy12_small_t16_40 --mode matched --hp copy12 --be small --twin-sizes 16,40 --twin-throttle 0 --persist off
CELL matched_copy12_large_t16_40 --mode matched --hp copy12 --be large --twin-sizes 16,40 --twin-throttle 0 --persist off
CELL matched_copy12_small_t16_16 --mode matched --hp copy12 --be small --twin-sizes 16,16 --twin-throttle 0 --persist off
CELL matched_copy12_large_t16_16 --mode matched --hp copy12 --be large --twin-sizes 16,16 --twin-throttle 0 --persist off
CELL matched_copy12_small_t16_96 --mode matched --hp copy12 --be small --twin-sizes 16,96 --twin-throttle 0 --persist off
CELL matched_copy12_large_t16_96 --mode matched --hp copy12 --be large --twin-sizes 16,96 --twin-throttle 0 --persist off
# T6 lever (P=24) + NEG carve-out tax (no co-runner) + POS copy4 vs stream96
CELL matched_copy8_small_t16_40_real --mode matched --hp copy8 --be small --twin-sizes 16,40 --twin-throttle 0 --persist real --P 24
CELL matched_copy8_large_t16_40_real --mode matched --hp copy8 --be large --twin-sizes 16,40 --twin-throttle 0 --persist real --P 24
CELL matched_copy8_small_t16_40_placebo --mode matched --hp copy8 --be small --twin-sizes 16,40 --twin-throttle 0 --persist placebo --P 24
CELL matched_copy8_large_t16_40_placebo --mode matched --hp copy8 --be large --twin-sizes 16,40 --twin-throttle 0 --persist placebo --P 24
CELL sens_copy8_none_off --mode sens --hp copy8 --be none --persist off --P 24
CELL sens_copy8_none_placebo --mode sens --hp copy8 --be none --persist placebo --P 24
CELL sens_copy4_stream96_real --mode sens --hp copy4 --be stream96 --persist real --P 24
CELL sens_copy4_stream96_placebo --mode sens --hp copy4 --be stream96 --persist placebo --P 24
# T9 occupy poll coupling (NEG = sens_gemm512_none)
CELL sens_gemm512_occupy_host --mode sens --hp gemm512 --be occupy --stop-mem host
CELL sens_gemm512_occupy_device --mode sens --hp gemm512 --be occupy --stop-mem device
# EFFICACY: each be used above vs copy16 (> 0.05); chase100 covered by T2 copy16 cells
CELL real_copy16_gateup1 --mode real --hp copy16 --be gateup1 --persist off
CELL real_copy16_down16 --mode real --hp copy16 --be down16 --persist off
CELL sens_copy16_stream2 --mode sens --hp copy16 --be stream2
CELL sens_copy16_stream48 --mode sens --hp copy16 --be stream48
CELL sens_copy16_stream96 --mode sens --hp copy16 --be stream96
CELL sens_copy16_stream100 --mode sens --hp copy16 --be stream100
CELL sens_copy16_occupy --mode sens --hp copy16 --be occupy
CELL matched_copy16_small_t16_40 --mode matched --hp copy16 --be small --twin-sizes 16,40 --twin-throttle 0 --persist off
CELL matched_copy16_large_t16_40 --mode matched --hp copy16 --be large --twin-sizes 16,40 --twin-throttle 0 --persist off
# SENSITIVITY: each hp used above vs stream96 (> 0.05); copy16 above
CELL sens_fma_stream96 --mode sens --hp fma --be stream96
CELL sens_gemm512_stream96 --mode sens --hp gemm512 --be stream96
CELL sens_copy12_stream96 --mode sens --hp copy12 --be stream96
CELL sens_copy8_stream96 --mode sens --hp copy8 --be stream96
CELL sens_copy4_stream96_off --mode sens --hp copy4 --be stream96 --persist off
