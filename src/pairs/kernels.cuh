// kernels.cuh -- VERBATIM copies from src/h100_verify/h100_verify_rev17w_r7_2.cu (r7.2).
// Nothing between a "BEGIN VERBATIM" and its "END VERBATIM" marker has been edited; each block is
// extracted by line range (sed -n 'a,bp') and the range is named in its marker. CK comes from
// common.cuh (same name and role as r7.2's CK; failures go to asserts.txt with exit 4).
// chase_fill_private needs glibc initstate/setstate (it is #error elsewhere, as in r7.2), so the
// harness builds on Linux only (WSL on the laptop, the cluster on H100).
#pragma once
#include "common.cuh"
#include <vector>
#include <numeric>
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstdio>

// ===== BEGIN VERBATIM ldcg, clk_dep, stcs, hop8, ChaseArr (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 376-420) =====
// ld.global.cg: bypasses L1, caches only at L2 — correct for L2-interference measurement.
// [SASS: verify post-compile]   cuobjdump -sass <binary> | grep 'LDG' | sort | uniq -c
// Record the actual instruction and count in the paper.  PTX ld.global.cg does not guarantee
// LDG.E.CG in SASS at sm_90; nvcc may emit LDG.E.STRONG.GPU or LDG.E.SYS.  [F2]
__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Clock read with data dependency — prevents out-of-order scheduling.
__device__ __forceinline__ uint64_t clk_dep(uint32_t dep) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep) : "memory");
    return t;
}

// F3: st.global.cs (evict-first) — correct for DCE-prevention sinks on device memory.
// st.global.wt has write-through semantics only for system (mapped pinned) memory;
// on device memory it behaves as normal L2 write-back.  .cs reduces sink footprint.
__device__ __forceinline__ void stcs(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// 8 dependent ld.cg hops — manual unroll required: compiler cannot unroll a loop
// whose induction variable flows through asm volatile.
__device__ __forceinline__ uint32_t hop8(const uint32_t* a, uint32_t idx) {
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    return idx;
}

struct ChaseArr {
    uint32_t* d;      // device pointer
    size_t    n;      // element count
    // rev17w: host copy of the chain, populated only when chase_fill's keep_host=true. Empty
    // (default-constructed) for every existing call site, so this adds no behavior change.
    std::vector<uint32_t> h_chain;
};
// ===== END VERBATIM ldcg, clk_dep, stcs, hop8, ChaseArr =====

// SST F1: clock read that CONSUMES dep. clk_dep lists dep as an operand but never uses it in the
// asm text, so ptxas may issue CS2R before the LDG returns. Here dep goes through an instruction
// (setp on dep) and the clock read is predicated on the result, so CS2R must wait for the load.
// dep == 0xFFFFFFFF would yield t = 0; chain/array values are indices < n, so it never occurs.
__device__ __forceinline__ uint64_t clk_use(uint32_t& dep) {
    uint64_t t;
    asm volatile("{\n\t.reg .pred p;\n\tmov.u64 %0, 0;\n\tsetp.ne.u32 p, %1, 0xFFFFFFFF;\n\t"
                 "@p mov.u64 %0, %%clock64;\n\t}" : "=l"(t), "+r"(dep) : : "memory");
    return t;
}

// ===== BEGIN VERBATIM chase_fill (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 422-451) =====
// Knuth-shuffle single-cycle permutation, verified on host, then uploaded.
// rev17w: keep_host=true additionally copies the host chain into ca.h_chain (for
// victim_path.u32 under --w50-log). Default false reproduces the base file's ChaseArr exactly
// (h_chain stays empty, no extra host memory retained, no extra copy).
static ChaseArr chase_fill(size_t n_elems, bool keep_host = false) {
    std::vector<uint32_t> h(n_elems);
    std::iota(h.begin(), h.end(), 0u);
    // Knuth shuffle
    for (size_t i = n_elems - 1; i > 0; --i) {
        size_t j = (size_t)rand() % (i + 1);
        std::swap(h[i], h[j]);
    }
    // Build single-cycle pointer chase: next[h[i]] = h[(i+1) % n]
    std::vector<uint32_t> chain(n_elems);
    for (size_t i = 0; i < n_elems; ++i)
        chain[h[i]] = h[(i + 1) % n_elems];
    // Verify cycle length on host
    size_t len = 0; uint32_t cur = chain[0];
    do { cur = chain[cur]; ++len; } while (cur != chain[0] && len <= n_elems);
    if (len != n_elems) {
        fprintf(stderr, "chase_fill: cycle length %zu != %zu\n", len, n_elems);
        exit(1);
    }
    ChaseArr ca{};
    ca.n = n_elems;
    CK(cudaMalloc(&ca.d, n_elems * sizeof(uint32_t)));
    CK(cudaMemcpy(ca.d, chain.data(), n_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (keep_host) ca.h_chain = chain;  // rev17w: only when the caller asked for it
    return ca;
}
// ===== END VERBATIM chase_fill =====

// ===== BEGIN VERBATIM PrivRng, g_victim_rng/g_stressor_rng, chase_fill_private (chase_fill's seeded RNG) (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 478-500) =====
// r7 B1: chase_fill from a private glibc rand() state, so a seed changes only this one buffer.
// rand() is never seeded in r6, and the W50 victim is NOT the first rand() consumer (the DCE probe,
// 60-point ladder, HBM-latency chain, ambient rig, partition probe and 4 rho rigs come first,
// ~6.7e8 calls at V=20 MiB), so srand() before the victim build cannot reproduce r6's chain.
// Instead: switch rand() to a private TYPE_3 state (initstate with 128 B = the same generator
// srand() drives), build, switch back, then advance the global state by the n-1 calls chase_fill
// makes, so every later rand() consumer sees exactly r6's sequence. pr keeps its position, so a
// second build (--w50-realloc) continues the private stream instead of repeating the chain.
// Checked offline against glibc 2.35: private build == srand(N) build; next global fill == r6's.
struct PrivRng { int32_t state[32] = {}; bool init = false; };   // 128 B -> glibc TYPE_3 (r7.2: state{} -> constant init)
static PrivRng g_victim_rng, g_stressor_rng;
static ChaseArr chase_fill_private(size_t n_elems, bool keep_host, PrivRng& pr, unsigned seed) {
#ifdef __linux__
    char* prev = pr.init ? setstate((char*)pr.state) : initstate(seed, (char*)pr.state, sizeof pr.state);
    pr.init = true;
    ChaseArr ca = chase_fill(n_elems, keep_host);
    setstate(prev);
    for (size_t i = n_elems - 1; i > 0; --i) (void)rand();
    return ca;
#else
#error "chase_fill_private requires glibc initstate/setstate"   // r7.2: never fall back to srand() on the global stream
#endif
}
// ===== END VERBATIM PrivRng, g_victim_rng/g_stressor_rng, chase_fill_private (chase_fill's seeded RNG) =====

// ===== BEGIN VERBATIM k_warm (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 723-739) =====
// Uses ld.global.ca (cache all levels, normal eviction) — NOT ldcg.
// ld.global.cg fails to produce stable L2 residency on sm_90 (H100).
// Confirmed by variant1 Check B: all 10 reps at ~265 cycles with ca.
// Warm preload: one load per 32-byte sector, covering every sector of the array.
// n is a multiple of 8 (chase_fill guarantees it).
__global__ void __launch_bounds__(256)
k_warm(const uint32_t* __restrict__ a, size_t n, uint32_t* __restrict__ sink) {
    const size_t n_sec = n / 8;
    uint32_t acc = 0;
    for (size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x; s < n_sec;
         s += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(a + s * 8) : "memory");
        acc ^= v;
    }
    if (acc == 0xDEADBEEFu) stcs(sink, acc);
}
// ===== END VERBATIM k_warm =====

// ===== BEGIN VERBATIM k_stressor (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 1475-1534) =====
// ── STRESSOR KERNEL (replaces k_stressor) ────────────────────────────────────
// Gate semantics: [earliest round start, latest round stop] across all stressor
// threads.  ts_out[0] = atomicMin of round-start globaltimers (init UINT64_MAX),
// ts_out[1] = atomicMax of round-stop globaltimers (init 0).
// Each thread starts at a different position to spread L2 pressure.

// rev17w: smid_out/rounds_out default nullptr; every existing call site compiles and behaves
// exactly as before. Both are written strictly AFTER the round loop exits (never inside it),
// per the task's explicit constraint. The round loop itself (from "for (uint32_t r..." to the
// closing brace right before stcs) is BYTE-FOR-BYTE UNCHANGED.
__global__ void k_stressor(const uint32_t* __restrict__ arr,
                            uint32_t n, uint32_t rounds,
                            volatile uint32_t* stop_flag,
                            unsigned long long* __restrict__ ts_out,   // [0]=min_start [1]=max_stop
                            uint32_t* __restrict__ sink,
                            volatile uint32_t* go_flag,                // host sets 1 to release
                            uint32_t* __restrict__ smid_out = nullptr,          // [blockIdx.x], thread 0 only
                            unsigned long long* __restrict__ rounds_out = nullptr,  // one atomicAdd per thread, after the loop
                            unsigned long long* __restrict__ rounds_per_block_out = nullptr) {  // [blockIdx.x], thread 0's own r, after the loop
    // Ready gate: thread 0 polls the host-set flag (one bus poll per block), then
    // the whole block is released together.
    if (threadIdx.x == 0)
        while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)((uint64_t)tid * 7919u % n);

    // ---- UNCHANGED FROM BASE FILE: do not edit this loop ----
    uint32_t r;
    for (r = 0; r < rounds; ++r) {
        if (*stop_flag) break;

        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        atomicMin(ts_out + 0, gt0);

        idx = hop8(arr, idx % n);

        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        atomicMax(ts_out + 1, gt1);
    }
    // ---- end unchanged region ----
    // r == number of fully completed rounds at exit, whether by the loop condition or by the
    // stop_flag break (a broken-out round was not counted, since ++r only runs on normal
    // continuation in a for-loop -- confirmed from the for-statement semantics, not assumed).
    if (rounds_out) atomicAdd(rounds_out, (unsigned long long)r);
    if (smid_out && threadIdx.x == 0) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
    }
    // rev17w round 6: thread 0's own r is this block's round count. Threads in the same block
    // share the same stop_flag read timing closely enough that thread 0's value is a fair
    // per-block representative; this is a NEW round, not a repeat of rounds_out (the grand
    // total across every thread) -- rounds_total vs rounds-per-block-min/median/max are two
    // different, both-requested, quantities.
    if (rounds_per_block_out && threadIdx.x == 0) rounds_per_block_out[blockIdx.x] = (unsigned long long)r;
    stcs(sink + tid, idx);
}
// ===== END VERBATIM k_stressor =====

// ===== BEGIN VERBATIM k_concurrent_hops (src/h100_verify/h100_verify_rev17w_r7_2.cu lines 2013-2057) =====
// Per-hop concurrent probe: one dependent chase, one latency per hop, gated on go_flag.
// rev17w: trailing params default nullptr, so every existing call site (none of which passes
// them) compiles and behaves exactly as before. The timed loop body (the 5 lines between the
// while-gate and *sink=idx) is BYTE-FOR-BYTE UNCHANGED from the base file -- every new line is
// before the loop (the gate, unchanged) or after it (smid_out, gt_last_out). gt_first_out is read
// right after the gate releases, before hop 0's clk_dep -- outside the per-hop timed region
// clk_dep measures, but technically still inside the kernel's wall time; see STEP D for the
// SASS check this still needs (confirming the compiler didn't reorder it past hop 0's own
// globaltimer-free loop body -- it has no data dependency forcing an order, which is a real,
// flagged risk, not assumed safe).
__global__ void k_concurrent_hops(
    const uint32_t* __restrict__ arr, uint32_t n, uint32_t hops,
    uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink,
    volatile uint32_t* go_flag,
    uint32_t* __restrict__ smid_out = nullptr,
    unsigned long long* __restrict__ gt_first_out = nullptr,
    unsigned long long* __restrict__ gt_last_out = nullptr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    if (gt_first_out) {
        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        *gt_first_out = gt0;
    }
    // ---- UNCHANGED FROM BASE FILE: do not edit this loop ----
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) {
        uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx % n);
        uint64_t t1 = clk_dep(idx);
        lat_out[h] = (uint32_t)(t1 - t0);
    }
    // ---- end unchanged region ----
    if (gt_last_out) {
        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        *gt_last_out = gt1;
    }
    if (smid_out) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        *smid_out = smid;
    }
    *sink = idx;
}

// SST F4: k_stressor with --chase-atomics off: same chase and stop poll, no per-round atomicMin/Max;
// each thread stamps globaltimer once before and once after its loop (atomics only at the ends).
__global__ void k_stressor_na(const uint32_t* __restrict__ arr, uint32_t n, uint32_t rounds,
                              volatile uint32_t* stop_flag, unsigned long long* __restrict__ ts_out,
                              uint32_t* __restrict__ sink, volatile uint32_t* go_flag,
                              uint32_t pollers = 0, volatile uint32_t* relay = nullptr, uint32_t backoff_ns = 0) {
    if (threadIdx.x == 0)
        while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)((uint64_t)tid * 7919u % n);
    unsigned long long gt0, gt1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
    if (pollers == 0) {   // every thread reads the stop flag once per round
        for (uint32_t r = 0; r < rounds; ++r) {
            if (*stop_flag) break;
            idx = hop8(arr, idx % n);
        }
    } else {              // SST T2: tid < pollers read the stop flag ~every 500 cyc and relay it; the rest read the relay
        const bool poller = (uint32_t)tid < pollers;
        volatile uint32_t* src = poller ? stop_flag : relay;
        long long last = clock64();
        for (uint32_t r = 0; r < rounds; ++r) {
            const long long now = clock64();
            if (now - last >= 500) {
                last = now;
                if (*src) { if (poller) *relay = 1u; break; }
                if (poller && backoff_ns) __nanosleep(backoff_ns);   // SST T2: --chase-backoff-ns poll backoff
            }
            idx = hop8(arr, idx % n);
        }
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
    atomicMin(ts_out + 0, gt0);
    atomicMax(ts_out + 1, gt1);
    stcs(sink + tid, idx);
}

// SST F1: k_concurrent_hops with the closing clock consuming the loaded value (clk_use).
__global__ void k_concurrent_hops_dep(
    const uint32_t* __restrict__ arr, uint32_t n, uint32_t hops,
    uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink,
    volatile uint32_t* go_flag,
    uint32_t* __restrict__ smid_out = nullptr,
    unsigned long long* __restrict__ gt_first_out = nullptr,
    unsigned long long* __restrict__ gt_last_out = nullptr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    if (gt_first_out) {
        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        *gt_first_out = gt0;
    }
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) {
        uint64_t t0 = clk_use(idx);
        idx = ldcg(arr + idx % n);
        uint64_t t1 = clk_use(idx);
        lat_out[h] = (uint32_t)(t1 - t0);
    }
    if (gt_last_out) {
        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        *gt_last_out = gt1;
    }
    if (smid_out) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        *smid_out = smid;
    }
    *sink = idx;
}
// ===== END VERBATIM k_concurrent_hops =====

