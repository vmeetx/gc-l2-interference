// kernels_new.cuh -- new pairs kernels (not r7.2 copies). Vocabulary: hp = timed latency-sensitive
// workload (partition A), be = best-effort co-runner (partition B), sampler = r7.2 k_concurrent_hops.
// Every cross-context signal goes through mapped host memory (ctx.cuh Shared), read volatile.
#pragma once
#include "kernels.cuh"
// T2 (2026-11-28): every stop-flag read in this file goes through stop_rd, which counts reads of the HOST-MAPPED
// stop flag (address set by the host before each be run). With --stop-mem device the count must be 0; with host
// it must be > 0 (positive control). Chase kernels (kernels.cuh, verbatim r7.2) are covered by a host assert instead.
__device__ unsigned long long g_mapped_stop_reads;
__device__ unsigned long long g_mapped_stop_addr;   // integer, not a pointer: a pointer-typed symbol binds the non-template cudaMemcpyToSymbol overload (nvcc #20091)
__device__ __forceinline__ uint32_t stop_rd(const volatile uint32_t* p) {
    if ((unsigned long long)(const void*)p == g_mapped_stop_addr) atomicAdd(&g_mapped_stop_reads, 1ull);
    return *p;
}
#include "ctx.cuh"

__device__ __forceinline__ u64 gtimer() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

// 16-byte ld.global.cg (L2 only), same caching rule as r7.2's ldcg.
__device__ __forceinline__ uint4 ldcg16(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// k_stamp: one thread. Optionally waits for *wait_slot != 0, then until globaltimer >= *wait_slot +
// delay_ns (either wait is abandoned if *stop becomes nonzero); writes globaltimer to *out_slot,
// then sets *flag = 1 (system-scope fences around both so the host and other contexts see them).
__global__ void k_stamp(const volatile u64* wait_slot, u64 delay_ns, volatile u64* out_slot,
                        volatile uint32_t* flag, const volatile uint32_t* stop) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (wait_slot) {
        u64 w;
        while ((w = *wait_slot) == 0ull) { if (stop && stop_rd(stop)) break; }
        if (w) { const u64 t = w + delay_ns; while (gtimer() < t) { if (stop && stop_rd(stop)) break; } }
    }
    const u64 t = gtimer();
    if (out_slot) *out_slot = t;
    __threadfence_system();
    if (flag) *flag = 1u;
    __threadfence_system();
}

// k_spin: one thread spins ns of globaltimer; out = {gt0, clk0, gt1, clk1} (clock-drift check).
// out may be null (duty-cycle off phase of the cuBLASLt be thread).
__global__ void k_spin(u64 ns, u64* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const u64 g0 = gtimer();
    const long long c0 = clock64();
    u64 g1; long long c1;
    do { g1 = gtimer(); c1 = clock64(); } while (g1 - g0 < ns);
    if (out) { out[0] = g0; out[1] = (u64)c0; out[2] = g1; out[3] = (u64)c1; }
}

// k_spin_until: one thread spins until *flag != 0 (read every kPollNs) or guard_ns has passed;
// out = {gt0, clk0, gt1, clk1, guard_hit}. B-partition clock probe for one hp block (amendment 4c).
constexpr u64 kSpinPollNs = 20000;
__global__ void k_spin_until(const volatile uint32_t* flag, u64 guard_ns, u64* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const u64 g0 = gtimer();
    const long long c0 = clock64();
    u64 g1 = g0, last = g0, hit = 0;
    long long c1 = c0;
    for (;;) {
        g1 = gtimer(); c1 = clock64();
        if (g1 - g0 >= guard_ns) { hit = 1; break; }
        if (g1 - last >= kSpinPollNs) { last = g1; if (*flag != 0u) break; }
    }
    out[0] = g0; out[1] = (u64)c0; out[2] = g1; out[3] = (u64)c1; out[4] = hit;
}

// ---- k_stream / k_occupy -----------------------------------------------------------------
// Output of one k_stream / k_occupy launch (device memory of the launching context).
// Init: bytes 0, t0 ~0ull (atomicMin), t1 0, stop_relay 0, go_relay 0.
// Stop/go relay: a mapped (PCIe) read costs microseconds (~80 us under WSL), so only block 0's
// thread 0 reads the mapped flags (stop every kPollNs) and relays them into device memory; every
// other block's thread 0 reads the device relay every kPollNs and the mapped flag itself only every
// kMappedFallbackNs (so a block-0 that is not resident cannot hang the grid). No warp waits for a
// poll except the polling warp: the stop decision is a __shared__ flag each warp checks per tile.
struct StreamOut { u64 bytes; u64 t0; u64 t1; uint32_t stop_relay; uint32_t go_relay; };
constexpr int kStreamThreads = 256;
constexpr int kStreamUnroll = 4;
constexpr size_t kTileElems = (size_t)kStreamThreads * kStreamUnroll;   // uint4 per 16 KiB host tile
constexpr size_t kTileBytes = kTileElems * 16;                          // 16 KiB (host footprint unit)
constexpr size_t kWarpTileElems = (size_t)32 * kStreamUnroll;           // uint4 per warp tile (2 KiB)
constexpr size_t kWarpTilesPerTile = kTileElems / kWarpTileElems;       // 8
constexpr u64 kPollNs = 20000;                                          // stop poll period
constexpr u64 kMappedFallbackNs = 2000000;                              // non-block-0 mapped poll

// Thread 0 only: true when the grid must stop.
__device__ __forceinline__ bool poll_stop(const volatile uint32_t* stop, StreamOut* out, u64 g,
                                          u64& last, u64& last_mapped) {
    if (g - last < kPollNs) return false;
    last = g;
    volatile uint32_t* relay = &out->stop_relay;
    if (blockIdx.x == 0 || g - last_mapped >= kMappedFallbackNs) {
        last_mapped = g;
        if (stop_rd(stop) != 0u) { *relay = 1u; return true; }
    }
    return *relay != 0u;
}

// Start protocol shared by k_stream and k_occupy: optional device wait on *go (onset; block 0
// waits on the mapped flag and relays it), then the block's first globaltimer stamp (atomicMin into
// out->t0); block 0 also publishes the stamp to *start_slot and sets *started (either may be null).
__device__ __forceinline__ void be_start(const volatile uint32_t* go, const volatile uint32_t* stop,
                                         StreamOut* out, volatile u64* start_slot, volatile uint32_t* started) {
    if (go && threadIdx.x == 0) {
        volatile uint32_t* relay = &out->go_relay;
        if (blockIdx.x == 0) {
            while (*go == 0u && stop_rd(stop) == 0u) { }
            *relay = 1u;
            __threadfence();
        } else {
            u64 lm = gtimer();
            while (*relay == 0u) {
                __nanosleep(1000);
                const u64 g = gtimer();
                if (g - lm >= kMappedFallbackNs) { lm = g; if (*go != 0u || stop_rd(stop) != 0u) break; }
            }
        }
    }
    __syncthreads();
    const u64 t0 = gtimer();
    if (threadIdx.x == 0) {
        atomicMin(&out->t0, t0);
        if (blockIdx.x == 0) {
            if (start_slot) *start_slot = t0;
            __threadfence_system();
            if (started) *started = 1u;
            __threadfence_system();
        }
    }
}

// k_stream: coalesced 16-byte ld.global.cg reads over n_tiles x 16 KiB. Each warp reads 2 KiB warp
// tiles (4 x 512 contiguous bytes), warp w of the grid starting at warp tile w and striding by the
// grid's warp count (mod the footprint), until stop. Optional throttle (every thread spins
// throttle_cyc clock64 cycles after each warp tile) and duty cycle (a warp loads only while
// globaltimer % period_ns < duty% of the period). out->bytes = bytes read, out->t0/t1 = first/last
// globaltimer over the grid.
__global__ void __launch_bounds__(kStreamThreads)
k_stream(const uint4* __restrict__ buf, size_t n_tiles, uint32_t throttle_cyc, uint32_t duty_pct,
         u64 period_ns, const volatile uint32_t* stop, const volatile uint32_t* go, StreamOut* out,
         volatile u64* start_slot, volatile uint32_t* started, uint4* __restrict__ sink) {
    __shared__ volatile uint32_t s_stop;
    if (threadIdx.x == 0) s_stop = 0u;
    be_start(go, stop, out, start_slot, started);   // contains __syncthreads
    const unsigned lane = threadIdx.x & 31u;
    const size_t n_wt = n_tiles * kWarpTilesPerTile;
    const size_t nw = (size_t)gridDim.x * (blockDim.x / 32u);
    size_t wt = ((size_t)blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u) % n_wt;
    const size_t step = nw % n_wt;
    const u64 on_ns = period_ns * duty_pct / 100u;
    u64 last = 0, last_m = 0;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    u64 tiles = 0;
    for (;;) {
        if (threadIdx.x == 0 && poll_stop(stop, out, gtimer(), last, last_m)) s_stop = 1u;
        if (s_stop) break;
        if (duty_pct < 100u) {
            while ((gtimer() % period_ns) >= on_ns && !s_stop) {
                __nanosleep(500);
                if (threadIdx.x == 0 && poll_stop(stop, out, gtimer(), last, last_m)) s_stop = 1u;
            }
            if (s_stop) break;
        }
        const uint4* p = buf + wt * kWarpTileElems + lane;
#pragma unroll
        for (int k = 0; k < kStreamUnroll; ++k) {
            const uint4 v = ldcg16(p + k * 32);
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
        ++tiles;
        wt += step; if (wt >= n_wt) wt -= n_wt;
        if (throttle_cyc) {
            const long long c0 = clock64();
            while ((u64)(clock64() - c0) < (u64)throttle_cyc) { }
        }
    }
    u64 b = tiles * (u64)(kStreamUnroll * 16);
    for (int o = 16; o > 0; o >>= 1) b += __shfl_down_sync(0xffffffffu, b, o);
    if (lane == 0) { atomicAdd(&out->bytes, b); atomicMax(&out->t1, gtimer()); }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xDEADBEEFu) sink[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// k_occupy: same grid and start/stop protocol as k_stream, no memory traffic (spins until stop).
__global__ void __launch_bounds__(kStreamThreads)
k_occupy(const volatile uint32_t* stop, StreamOut* out, volatile u64* start_slot, volatile uint32_t* started) {
    __shared__ volatile uint32_t s_stop;
    if (threadIdx.x == 0) s_stop = 0u;
    be_start(nullptr, stop, out, start_slot, started);
    u64 last = 0, last_m = 0;
    for (;;) {
        if (threadIdx.x == 0 && poll_stop(stop, out, gtimer(), last, last_m)) s_stop = 1u;
        if (s_stop) break;
    }
    if ((threadIdx.x & 31u) == 0) atomicMax(&out->t1, gtimer());
}

// k_copy: Y[i] = X[i] over n16 x 16 bytes (X and Y halves of one allocation), grid-stride. When smid_slot is
// set, CTA 0 thread 0 writes its %smid there (amendment 4 section 15: hp CTA-0 SM id per launch).
__global__ void __launch_bounds__(256)
k_copy(const uint4* __restrict__ X, uint4* __restrict__ Y, size_t n16, uint32_t* smid_slot) {
    if (smid_slot && blockIdx.x == 0 && threadIdx.x == 0) { uint32_t s; asm("mov.u32 %0, %%smid;" : "=r"(s)); *smid_slot = s; }
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x)
        Y[i] = X[i];
}

// k_residency: one thread times n loads buf[off[i]] (off = element offsets of distinct lines) with
// ld.global.cg bracketed by data-dependent clock64 reads (r7.2 clk_dep), lat[i] in cycles.
__global__ void k_residency(const uint32_t* __restrict__ buf, const uint32_t* __restrict__ off, uint32_t n,
                            uint32_t* __restrict__ lat, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t o = off[i];
        const uint64_t t0 = clk_dep(o);
        const uint32_t v = ldcg(buf + o);
        const uint64_t t1 = clk_dep(v);
        lat[i] = (uint32_t)(t1 - t0);
        acc ^= v;
    }
    *sink = acc;
}

// SST F3: body VERBATIM from k_fma_loop (src/h100_verify/h100_verify_rev17w_r7_2.cu:1632-1638); smid_slot added
// (CTA-0 %smid, F7) before the chain, outside it. No memory traffic except the final per-thread store.
__global__ void k_fma_loop(float* __restrict__ out, uint32_t iters, uint32_t* smid_slot) {
    if (smid_slot && blockIdx.x == 0 && threadIdx.x == 0) { uint32_t s; asm("mov.u32 %0, %%smid;" : "=r"(s)); *smid_slot = s; }
    float a = (float)threadIdx.x * 1e-3f;
    const float b = 0.999999f, c = 1e-7f;
#pragma unroll 8
    for (uint32_t i = 0; i < iters; ++i) a = fmaf(a, b, c);
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}

// SST F1: k_residency with clk_use (closing clock consumes v).
__global__ void k_residency_dep(const uint32_t* __restrict__ buf, const uint32_t* __restrict__ off, uint32_t n,
                                uint32_t* __restrict__ lat, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t o = off[i];
        const uint64_t t0 = clk_use(o);
        uint32_t v = ldcg(buf + o);
        const uint64_t t1 = clk_use(v);
        lat[i] = (uint32_t)(t1 - t0);
        acc ^= v;
    }
    *sink = acc;
}

// --log-smid (opt-in, MECH/RW placement log; launched once before warm-up, never in a timed block): one block per SM
// (host forces 1 block/SM with dynamic shared memory). Thread 0 times ONE ld.global.cg of a fixed line, reps times, with
// the closing clock consuming the loaded value (clk_use, as k_residency_dep); mask = 0 from the host keeps the address fixed.
__global__ void k_smid_lat(const uint32_t* __restrict__ line, uint32_t mask, uint32_t reps, uint32_t* __restrict__ smid,
                           uint32_t* __restrict__ lat, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0) return;
    uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    uint32_t o = 0, acc = 0;
    for (uint32_t i = 0; i < reps; ++i) {
        const uint64_t t0 = clk_use(o);
        uint32_t v = ldcg(line + (o & mask));
        const uint64_t t1 = clk_use(v);
        lat[blockIdx.x * reps + i] = (uint32_t)(t1 - t0);
        acc ^= v; o = v;
    }
    smid[blockIdx.x] = s;
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// SST R1: per-hop timing overhead. Same clk_use pair as k_concurrent_hops_dep with no load between,
// run once before the walk (separate launch, so k_concurrent_hops_dep is unchanged).
__global__ void k_clock_overhead_dep(uint32_t reps, uint32_t* __restrict__ lat, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t d = 0;
    for (uint32_t i = 0; i < reps; ++i) {
        const uint64_t t0 = clk_use(d);
        const uint64_t t1 = clk_use(d);
        lat[i] = (uint32_t)(t1 - t0);
        d += (uint32_t)(t1 - t0) >> 31;
    }
    *sink = d;
}

// ---- MECH (opt-in, --stream-unroll / --be copy64; the default path still launches k_stream above) ----
// k_stream_u<U, COPY>: k_stream's start/stop protocol without throttle/duty. Warp tile = 32 x U uint4; each
// thread issues its U independent 16-byte ld.volatile.global.v4.u32 loads before any use (MECH H1: in-flight depth), then
// folds them (read) or stores them to dst at the same offsets (COPY). n_wt warp tiles; warp w starts at
// warp tile w and strides by the grid's warp count (mod n_wt). out->bytes = bytes read (+ bytes written if COPY).
// 16-byte ld.volatile.global (L2, not L1-cached; ptxas keeps volatile accesses in program order).
__device__ __forceinline__ uint4 ldvol16(const uint4* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
template <int U, bool COPY>
__global__ void __launch_bounds__(kStreamThreads)
k_stream_u(const uint4* __restrict__ buf, uint4* __restrict__ dst, size_t n_wt, const volatile uint32_t* stop,
           StreamOut* out, volatile u64* start_slot, volatile uint32_t* started, uint4* __restrict__ sink) {
    __shared__ volatile uint32_t s_stop;
    if (threadIdx.x == 0) s_stop = 0u;
    be_start(nullptr, stop, out, start_slot, started);   // contains __syncthreads
    const unsigned lane = threadIdx.x & 31u;
    const size_t nw = (size_t)gridDim.x * (blockDim.x / 32u);
    size_t wt = ((size_t)blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u) % n_wt;
    const size_t step = nw % n_wt;
    u64 last = 0, last_m = 0;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    u64 tiles = 0;
    for (;;) {
        if (threadIdx.x == 0 && poll_stop(stop, out, gtimer(), last, last_m)) s_stop = 1u;
        if (s_stop) break;
        const size_t base = wt * (32u * U) + lane;
        uint4 v[U];
#pragma unroll
        for (int k = 0; k < U; ++k) v[k] = ldvol16(buf + base + k * 32);   // volatile: issue order 0..U-1 is kept
        // fold from the LAST load, rotating after each xor: not reassociable, so no consumer can issue before load U-1
#pragma unroll
        for (int k = U - 1; k >= 0; --k) {
            if (COPY) dst[base + k * 32] = v[k];
            else {
                acc.x = __funnelshift_l(acc.x ^ v[k].x, acc.x ^ v[k].x, 1); acc.y = __funnelshift_l(acc.y ^ v[k].y, acc.y ^ v[k].y, 1);
                acc.z = __funnelshift_l(acc.z ^ v[k].z, acc.z ^ v[k].z, 1); acc.w = __funnelshift_l(acc.w ^ v[k].w, acc.w ^ v[k].w, 1);
            }
        }
        ++tiles;
        wt += step; if (wt >= n_wt) wt -= n_wt;
    }
    u64 b = tiles * (u64)(U * 16) * (COPY ? 2u : 1u);
    for (int o = 16; o > 0; o >>= 1) b += __shfl_down_sync(0xffffffffu, b, o);
    if (lane == 0) { atomicAdd(&out->bytes, b); atomicMax(&out->t1, gtimer()); }
    if (!COPY && (acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xDEADBEEFu) sink[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
