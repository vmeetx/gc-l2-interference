// h100rev10testing.cu — diagnostic-only, self-contained (CUDA runtime API, no -lcuda).
// Build:  nvcc -O2 -arch=sm_90 -std=c++17 h100rev10testing.cu -o h100rev10testing
//
// Question: why does the rev10 ladder read ~685 cycles at every size from 1 MB?
//   Check A: does a fresh array reach L2 without a flush?
//   Check B: does k_warm populate L2 for a 1 MB array, and does it stay there?
//   Check C: cold baseline, fresh allocation per rep.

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

static int    g_sm_count = 0;
static size_t g_l2_bytes = 0;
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

// VARIANT 1: warm uses ld.global.ca (L1+L2, normal policy). k_chase keeps ld.global.cg.
// One load per 32 B sector.
__global__ void k_warm_diag(const uint32_t* __restrict__ a, size_t n, uint32_t* __restrict__ sink) {
    const size_t n_sec = n / 8;
    uint32_t acc = 0;
    for (size_t s = (size_t)blockIdx.x * blockDim.x + threadIdx.x; s < n_sec;
         s += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(a + s * 8) : "memory");
        acc ^= v;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

// Two full passes with evict-first loads over the flush buffer.
__global__ void k_flush_diag(const uint32_t* __restrict__ buf, size_t n, uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            uint32_t v;
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(buf + i) : "memory");
            acc ^= v;
        }
    if (acc == 0xDEADBEEFu) *sink = acc;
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

// Single-cycle random chase: next[perm[i]] = perm[(i+1) % n].  Fisher-Yates via std::shuffle.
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

static double median_u32(std::vector<uint32_t> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Shared infrastructure from the spec.  Not called by any check, because the spec's
// checks run without a flush.  Kept so the flush can be added without rewriting it.
[[maybe_unused]]
static void flush_l2_diag() {   // allocate 110 MB, walk it twice, free it
    const size_t n = (size_t)110 << 18;          // 110 MiB in uint32 elements
    uint32_t *buf, *sink;
    CK(cudaMalloc(&buf, n * sizeof(uint32_t)));
    CK(cudaMalloc(&sink, sizeof(uint32_t)));
    CK(cudaMemset(buf, 0, n * sizeof(uint32_t)));
    k_flush_diag<<<g_sm_count * 4, 256>>>(buf, n, sink);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(buf));
    CK(cudaFree(sink));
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

// Runs one chase measurement on d and returns the median per-step cycles.
static double chase_p50(const uint32_t* d, uint32_t* d_lat, uint32_t* d_sink) {
    k_chase_diag<<<1, 32>>>(d, CHASE_STEPS, d_lat, d_sink);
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

// ── checks ───────────────────────────────────────────────────────────────────

// Returns true if any size up to 24 MB reads as L2 (flush judged the culprit).
static bool check_A(std::mt19937_64& rng, uint32_t* d_lat, uint32_t* d_sink) {
    printf("\n[CHECK A] Does skipping l2_flush() reveal L2 latency?\n");
    const int sizes[] = { 1, 4, 8, 16, 24, 32, 48 };
    bool any_small_l2 = false;
    for (int mb : sizes) {
        size_t n = ((size_t)mb << 20) / sizeof(uint32_t);
        uint32_t* d = make_chase(n, rng);
        warm_diag(d, n);                      // NO flush before or after
        double p = chase_p50(d, d_lat, d_sink);
        CK(cudaFree(d));
        printf("  CheckA %2d MB p50=%4.0f cyc %s\n", mb, p, tier(p));
        if (mb <= 24 && p < 400.0) any_small_l2 = true;
    }
    if (any_small_l2)
        printf("[CHECK A RESULT] Flush buffer IS the culprit — skipping flush reveals L2 latency\n");
    else
        printf("[CHECK A RESULT] Flush buffer NOT culprit — DRAM latency persists without flush\n");
    return any_small_l2;
}

// Returns 0 = k_warm not loading, 1 = populates and stays, 2 = unstable.
static int check_B(std::mt19937_64& rng, uint32_t* d_lat, uint32_t* d_sink) {
    printf("\n[CHECK B] Does k_warm populate L2? (1 MB only, repeated measurement)\n");
    const size_t n = (size_t)1 << 18;   // 1 MiB of uint32
    uint32_t* d = make_chase(n, rng);
    warm_diag(d, n);                    // no flush at any point
    std::vector<double> reps;
    for (int i = 0; i < 10; ++i) {
        double p = chase_p50(d, d_lat, d_sink);
        reps.push_back(p);
        printf("  CheckB rep %2d p50=%4.0f cyc %s\n", i + 1, p, tier(p));
    }
    CK(cudaFree(d));

    bool all_dram = std::all_of(reps.begin(), reps.end(), [](double p) { return p > 500; });
    bool stays_l2 = reps[0] < 400.0 &&
                    std::all_of(reps.begin() + 1, reps.end(), [](double p) { return p < 400.0; });
    if (all_dram) { printf("[CHECK B RESULT] k_warm NOT loading into L2 — measurement kernel sees DRAM every rep\n"); return 0; }
    if (stays_l2) { printf("[CHECK B RESULT] k_warm IS populating L2 — latency stable at L2 tier\n"); return 1; }
    printf("[CHECK B RESULT] Unstable — possible thrashing or partial L2 population\n");
    return 2;
}

static void check_C(std::mt19937_64& rng, uint32_t* d_lat, uint32_t* d_sink) {
    printf("\n[CHECK C] Does k_chase_diag self-evict during measurement? (1 MB, 10 cold reps)\n");
    const size_t n = (size_t)1 << 18;
    bool all_dram = true;
    for (int i = 0; i < 10; ++i) {
        uint32_t* d = make_chase(n, rng);   // fresh allocation each rep, no flush, no warm
        double p = chase_p50(d, d_lat, d_sink);
        CK(cudaFree(d));
        printf("  CheckC rep %2d p50=%4.0f cyc %s\n", i + 1, p, tier(p));
        if (p <= 500) all_dram = false;
    }
    if (all_dram) printf("[CHECK C RESULT] First-access latency is DRAM — cold allocation always misses (expected)\n");
    else          printf("[CHECK C RESULT] Some cold reps read below 500 cyc — cold baseline is not DRAM\n");
    printf("Note: if Check A also fails, working set never reaches L2 regardless of warm state\n");
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    g_sm_count = prop.multiProcessorCount;
    g_l2_bytes = (size_t)prop.l2CacheSize;
    printf("Device: %s  sm_%d%d  SMs=%d  L2=%.1f MiB\n",
           prop.name, prop.major, prop.minor, g_sm_count, g_l2_bytes / 1048576.0);

    measure_clock();
    printf("Clock: %.3f GHz (dependent-chain probe)\n", g_ghz);

    std::mt19937_64 rng(12345);   // fixed seed so the run can be reproduced
    uint32_t *d_lat, *d_sink;
    CK(cudaMalloc(&d_lat, CHASE_STEPS * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    bool a = check_A(rng, d_lat, d_sink);
    int  b = check_B(rng, d_lat, d_sink);
    check_C(rng, d_lat, d_sink);

    // Primary culprit diagnosis, per the spec's decision tree.
    const char* culprit;
    if (a)
        culprit = "l2_flush() residue prevents warm data from landing. Fix: free flush buffer immediately after flush, before warm.";
    else if (b == 0)
        culprit = "k_warm is not populating L2. Check ld.global.cg policy or grid dimensions.";
    else if (b == 1)
        culprit = "k_warm loads correctly but something between warm and measure evicts the data. Suspect flush buffer reallocation or inter-kernel eviction.";
    else
        culprit = "Unresolved: Check B is unstable and Check A shows DRAM. Inspect the rows above.";

    printf("\n═══════════════════════════════════════════\n");
    printf("  h100rev10testing — ladder culprit summary\n");
    printf("═══════════════════════════════════════════\n");
    printf("  Check A (no-flush):   %s\n", a ? "PASS (flush culprit)" : "FAIL (deeper issue)");
    printf("  Check B (warm loads): %s\n", b == 1 ? "PASS (warm works)" : (b == 0 ? "FAIL (warm not loading)" : "UNSTABLE"));
    printf("  Check C (self-evict): expected DRAM on cold allocation\n");
    printf("  Primary culprit diagnosis: %s\n", culprit);
    printf("═══════════════════════════════════════════\n");

    CK(cudaFree(d_lat));
    CK(cudaFree(d_sink));
    return 0;
}
