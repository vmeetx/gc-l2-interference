// rev10_debug_fused_warm_chase.cu — diagnostic only, self-contained (CUDA runtime API, no -lcuda).
// Build:  nvcc -O2 -arch=sm_90 -std=c++17 rev10_debug_fused_warm_chase.cu -o rev10_debug_fused_warm_chase
//
// Question: does warming and chasing inside ONE kernel launch (no inter-kernel gap,
// no host sync between warm and chase) read L2 latency where the separate-launch path reads DRAM?
//
// Warm operator is ld.global.cg in both paths, same as rev10_debug_baseline_cg.cu.
// Only the launch structure changes, so any difference is attributable to fusion.
//
// Per size, 5 reps, fresh allocation per rep, same permutation seed in both paths:
//   separate: k_warm_diag  -> cudaDeviceSynchronize -> k_chase_diag
//   fused:    k_fused_warm_chase (1 block, 1024 threads: warm, __syncthreads, thread 0 chases)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <numeric>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const uint32_t CHASE_STEPS = 1024;   // per-step samples per measurement
static const int      FUSED_THREADS = 1024; // fixed; s_acc is sized to match
static const int      REPS = 5;

static int    g_sm_count = 0;
static double g_ghz      = 0.0;

// ── device primitives ────────────────────────────────────────────────────────

__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t clk_dep(uint32_t dep) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep) : "memory");
    return t;
}

// Single-thread dependent chase; records each step's cycles.
__global__ void k_chase_diag(const uint32_t* __restrict__ arr, uint32_t steps,
                             uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t idx = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx);
        uint64_t t1 = clk_dep(idx);
        lat_out[s] = (uint32_t)(t1 - t0);
    }
    *sink = idx;
}

// Separate-launch warm: parallel sector touch, one load per 32 B sector.
__global__ void k_warm_diag(const uint32_t* __restrict__ a, size_t n, uint32_t* __restrict__ sink) {
    const size_t n_sec = n / 8;
    uint32_t acc = 0;
    for (size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x; s < n_sec;
         s += (size_t)gridDim.x * blockDim.x)
        acc ^= ldcg(a + s * 8);
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// Fused warm + chase, one launch.  One block, FUSED_THREADS threads.
// Every thread warms its strided sectors, stores its accumulator to shared memory so the
// warm loads must return before the barrier, then thread 0 runs the dependent chase.
__global__ void k_fused_warm_chase(const uint32_t* __restrict__ arr, size_t n, uint32_t steps,
                                   uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink) {
    __shared__ uint32_t s_acc[FUSED_THREADS];
    const size_t n_sec = n / 8;
    uint32_t acc = 0;
    for (size_t s = threadIdx.x; s < n_sec; s += blockDim.x)
        acc ^= ldcg(arr + s * 8);
    s_acc[threadIdx.x] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t idx = 0;
        for (uint32_t i = 0; i < steps; ++i) {
            uint64_t t0 = clk_dep(idx);
            idx = ldcg(arr + idx);
            uint64_t t1 = clk_dep(idx);
            lat_out[i] = (uint32_t)(t1 - t0);
        }
        // Keep the warm reduction observable without changing the chase timing.
        *sink = idx ^ s_acc[0];
    }
}

// Clock probe: dependent integer chain between two clock64 reads.
__global__ void k_clock(uint64_t* out, uint32_t iters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = 1;
    uint64_t t0 = clk_dep(acc);
    for (uint32_t i = 0; i < iters; ++i) acc = acc * 1664525u + 1013904223u;
    uint64_t t1 = clk_dep(acc);
    out[0] = t1 - t0;
    out[1] = acc;
}

// ── host helpers ─────────────────────────────────────────────────────────────

// Single-cycle random chase: next[perm[i]] = perm[(i+1) % n].
static uint32_t* make_chase(size_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint32_t> next(n);
    for (size_t i = 0; i < n; ++i) next[perm[i]] = perm[(i + 1) % n];
    uint32_t* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(uint32_t)));
    CK(cudaMemcpy(d, next.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return d;
}

static double median_d(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double median_u32(const std::vector<uint32_t>& v) {
    std::vector<uint32_t> s(v);
    std::sort(s.begin(), s.end());
    return s[s.size() / 2];
}

static void warm_diag(const uint32_t* d, size_t n) {
    size_t need = (n / 8 + 255) / 256;
    int blocks = (int)std::min<size_t>(need, (size_t)g_sm_count * 4);
    uint32_t* sink;
    CK(cudaMalloc(&sink, sizeof(uint32_t)));
    k_warm_diag<<<blocks, 256>>>(d, n, sink);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(sink));
}

// Separate path: chase only, after the warm kernel has completed.
static double chase_p50(const uint32_t* d, uint32_t* d_lat, uint32_t* d_sink) {
    k_chase_diag<<<1, 32>>>(d, CHASE_STEPS, d_lat, d_sink);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(CHASE_STEPS);
    CK(cudaMemcpy(h.data(), d_lat, CHASE_STEPS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return median_u32(h);
}

// Fused path: warm and chase in one launch.
static double fused_p50(const uint32_t* d, size_t n, uint32_t* d_lat, uint32_t* d_sink) {
    k_fused_warm_chase<<<1, FUSED_THREADS>>>(d, n, CHASE_STEPS, d_lat, d_sink);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(CHASE_STEPS);
    CK(cudaMemcpy(h.data(), d_lat, CHASE_STEPS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return median_u32(h);
}

static const char* tier(double cyc) { return cyc < 400.0 ? "[L2]" : "[DRAM]"; }

static void measure_clock() {
    uint64_t* d_out;
    CK(cudaMalloc(&d_out, 2 * sizeof(uint64_t)));
    const uint32_t iters = 1u << 24;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    k_clock<<<1, 32>>>(d_out, 1000);           // warmup
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    k_clock<<<1, 32>>>(d_out, iters);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    uint64_t h[2];
    CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    g_ghz = (double)h[0] / (ms * 1e6);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaFree(d_out));
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    g_sm_count = prop.multiProcessorCount;
    printf("Device: %s  sm_%d%d  SMs=%d  L2=%.1f MiB\n",
           prop.name, prop.major, prop.minor, g_sm_count, prop.l2CacheSize / 1048576.0);

    measure_clock();
    printf("Clock: %.3f GHz (dependent-chain probe)\n", g_ghz);

    uint32_t *d_lat, *d_sink;
    CK(cudaMalloc(&d_lat, CHASE_STEPS * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    const int sizes[] = { 1, 4, 8, 16, 24, 32, 48 };
    printf("\n%-6s %-16s %-16s\n", "MB", "separate p50", "fused p50");
    for (int mb : sizes) {
        size_t n = ((size_t)mb << 20) / sizeof(uint32_t);
        std::vector<double> sep, fus;
        for (int r = 0; r < REPS; ++r) {
            std::mt19937_64 rng_a(12345 + r);
            uint32_t* d = make_chase(n, rng_a);
            warm_diag(d, n);
            sep.push_back(chase_p50(d, d_lat, d_sink));
            CK(cudaFree(d));

            std::mt19937_64 rng_b(12345 + r);
            d = make_chase(n, rng_b);
            fus.push_back(fused_p50(d, n, d_lat, d_sink));
            CK(cudaFree(d));
        }
        double ms = median_d(sep), mf = median_d(fus);
        printf("%-6d %5.0f %-9s %5.0f %-9s\n", mb, ms, tier(ms), mf, tier(mf));
    }

    printf("\nRead: if fused reads [L2] where separate reads [DRAM] at small sizes,\n");
    printf("the inter-kernel gap / host sync is where the warm is lost.\n");
    printf("If both read [DRAM], fusion does not help and the warm operator is the next suspect.\n");

    CK(cudaFree(d_lat));
    CK(cudaFree(d_sink));
    return 0;
}
