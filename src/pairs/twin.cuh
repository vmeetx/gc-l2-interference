// twin.cuh — MECH Step 2 read-kernel template (_private/roadmap/MECH_STEP1_2026-11-29.md section 3).
// One template, two modes, launched exactly like the cuBLAS be (gemm_thread host loop, finite kernel, no stop polling).
//   MODE 0 gemv:   y[n] = sum_k W[n,k] x[k], W bf16 [N,K] row-major (the gateup1 weight layout, blas.cuh gemm_alloc B),
//                  x bf16 [K] (gemm_alloc A) staged in shared memory as fp32, y fp32.
//   MODE 1 stream: the same weight loads in the same order; values XOR-folded into one 32-bit checksum (no x, no FMA).
// Parameters: VEC = bytes per load {4, 8, 16}; U = independent loads per thread per loop iteration {1, 2, 4, 8};
// grid = C CTAs per SM x SMs of the be context; T threads per CTA. Each warp walks whole rows (row n = warp, warp + nwarps, ...);
// one loop iteration loads U chunks of 32 x VEC contiguous bytes (lane l takes bytes [l*VEC, l*VEC + VEC) of each chunk).
// Bytes in flight per SM (upper bound, by construction): C x T x U x VEC (twin_bif_per_sm). The U loads of an iteration are
// volatile asm issued before any consumer, so all U can be outstanding at once (SASS gate: twin_sass_gate.sh).
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include <string>

template <int VEC> struct TwinVec;
template <> struct TwinVec<4> { typedef uint32_t T; static constexpr int W = 1; };
template <> struct TwinVec<8> { typedef uint2 T; static constexpr int W = 2; };
template <> struct TwinVec<16> { typedef uint4 T; static constexpr int W = 4; };
__device__ __forceinline__ void tw_ld(const void* p, uint32_t& v) { asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); }
__device__ __forceinline__ void tw_ld(const void* p, uint2& v) { asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); }
__device__ __forceinline__ void tw_ld(const void* p, uint4& v) {
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ uint32_t tw_word(const uint32_t& v, int i) { return v; }
__device__ __forceinline__ uint32_t tw_word(const uint2& v, int i) { return i ? v.y : v.x; }
__device__ __forceinline__ uint32_t tw_word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ unsigned long long tw_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// rec (residency log, info only): when non-null, thread 0 of CTA b writes rec[3b] = %smid, rec[3b+1] = globaltimer at entry,
// rec[3b+2] = globaltimer after the CTA finished its rows (barrier first). Used once per process at setup, never in timed launches.
template <int VEC, int U, int MODE>
__global__ void __launch_bounds__(1024)
k_twin(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ y, uint32_t* __restrict__ ck,
       int N, int K, unsigned long long* __restrict__ rec) {
    typedef typename TwinVec<VEC>::T V;
    extern __shared__ float xs[];
    unsigned long long r_t0 = 0; unsigned r_sm = 0;
    if (rec && threadIdx.x == 0) { asm volatile("mov.u32 %0, %%smid;" : "=r"(r_sm)); r_t0 = tw_gt(); }
    if (MODE == 0) {
        for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = __bfloat162float(x[k]);
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const long wg = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = ((long)gridDim.x * blockDim.x) >> 5;
    const int iters = (K * 2) / (U * 32 * VEC);
    uint32_t cx = 0u;
#pragma unroll 1
    for (long n = wg; n < N; n += nw) {
        const char* row = (const char*)(W + (size_t)n * K);
        float acc = 0.f;
#pragma unroll 1
        for (int it = 0; it < iters; ++it) {
            V v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) tw_ld(row + ((size_t)(it * U + u) * 32 + lane) * VEC, v[u]);
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int j = 0; j < TwinVec<VEC>::W; ++j) {
                    const uint32_t w = tw_word(v[u], j);
                    if (MODE == 0) {
                        const int k0 = ((it * U + u) * 32 + lane) * (VEC / 2) + 2 * j;
                        acc = fmaf(__uint_as_float(w << 16), xs[k0], acc);
                        acc = fmaf(__uint_as_float(w & 0xFFFF0000u), xs[k0 + 1], acc);
                    } else cx ^= w;
                }
            }
        }
        if (MODE == 0) {
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) y[n] = acc;
        }
    }
    if (MODE == 1) {
        for (int o = 16; o > 0; o >>= 1) cx ^= __shfl_down_sync(0xffffffffu, cx, o);
        if (lane == 0 && cx) atomicXor(ck, cx);
    }
    if (rec) {
        __syncthreads();
        if (threadIdx.x == 0) { rec[3 * blockIdx.x] = r_sm; rec[3 * blockIdx.x + 1] = r_t0; rec[3 * blockIdx.x + 2] = tw_gt(); }
    }
}

typedef void (*TwinFn)(const __nv_bfloat16*, const __nv_bfloat16*, float*, uint32_t*, int, int, unsigned long long*);
template <int V, int U> inline TwinFn twin_fn2(int m) { return m ? k_twin<V, U, 1> : k_twin<V, U, 0>; }
template <int V> inline TwinFn twin_fn1(int u, int m) {
    switch (u) { case 1: return twin_fn2<V, 1>(m); case 2: return twin_fn2<V, 2>(m); case 4: return twin_fn2<V, 4>(m); case 8: return twin_fn2<V, 8>(m); }
    return nullptr;
}
inline TwinFn twin_fn(int vec, int u, int mode) {
    if (vec == 16 && u == 16) return twin_fn2<16, 16>(mode);   // MECHX2a: U 16 only at 16 B (26 instances in all)
    switch (vec) { case 4: return twin_fn1<4>(u, mode); case 8: return twin_fn1<8>(u, mode); case 16: return twin_fn1<16>(u, mode); }
    return nullptr;
}
struct TwinP { int mode = -1, vec = 16, u = 4, c = 2, t = 256, grid = 0; };   // mode -1: not a twin; grid > 0: total CTAs (overrides c)
// KNOWN (MECH Step 2 Part 1, 2026-11-29, scratch/tw_loop.sh on the sm_90 SASS): in these instances the compiler schedules a
// consumer of a weight load before the U-th weight LDG, so C x T x U x VEC is an UPPER BOUND on bytes in flight, not exact.
// Not fixed (decision 2026-11-29); logged in meta as bif_formula.
inline bool twin_bif_upper_bound(int vec, int u, int mode) {
    return (vec == 16 && (u == 8 || u == 4) && mode == 1) || (vec == 16 && u == 2 && mode == 0) || (vec == 8 && u == 8)
        || (vec == 8 && u == 4 && mode == 0) || (vec == 4 && u == 8 && mode == 0)    // 7/24 after rec param (was 5/24 in Part 1)
        || (vec == 16 && u == 16);   // MECHX2a: both U 16 instances (9/26); run_gated.pbs fails TWIN_BIF_LIST if this list != the SASS gate
}
inline long long twin_bif_per_sm(const TwinP& p) { return (long long)p.c * p.t * p.u * p.vec; }
// Parameter check (host, no GPU): "" if valid, else the reason. K is the row length in bf16 elements.
inline std::string twin_param_error(const TwinP& p, int K) {
    if (p.mode != 0 && p.mode != 1) return "mode must be gemv or stream";
    if (p.vec != 4 && p.vec != 8 && p.vec != 16) return "--tw-vec must be 4, 8 or 16 (bytes per load)";
    if (p.u != 1 && p.u != 2 && p.u != 4 && p.u != 8 && !(p.u == 16 && p.vec == 16)) return "--tw-unroll must be 1, 2, 4 or 8 (16 only with --tw-vec 16)";
    if (p.t < 32 || p.t > 1024 || p.t % 32) return "--tw-threads must be a multiple of 32 in [32, 1024]";
    if (p.grid == 0 && (p.c < 1 || p.c > 32)) return "--tw-ctas-sm must be in [1, 32]";
    if (p.grid < 0 || p.grid > 65535) return "--tw-grid must be in [1, 65535] (total CTAs)";
    if ((K * 2) % (p.u * 32 * p.vec)) return "row bytes " + std::to_string(K * 2) + " not divisible by unroll x 32 x vec";
    return "";
}
