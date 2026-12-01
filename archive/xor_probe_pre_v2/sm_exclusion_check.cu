// REPO HEADER (2026-10-22). Purpose: SOLO / GREEN / SHARED latency distributions. Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda sm_exclusion_check.cu -o sm_exclusion_check
// Run: ./sm_exclusion_check --seed S (driven by run_smcheck.sh). Supersedes: none.
// sm_exclusion_check.cu — do green contexts give true SM exclusion?
// Compares the chase-latency distribution of a victim run SOLO, in GREEN contexts with a
// dummy chase on the other partition, and in SHARED (two plain streams).
// Build (cluster): nvcc -O2 -arch=sm_90 -std=c++17 -lcuda sm_exclusion_check.cu -o sm_exclusion_check
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <cstring>
#include <unistd.h>
#include <utility>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const size_t ARR_MB = 20;
static const int TRIALS = 500, N_HOPS = 4096, WARM_BLOCKS = 264;
enum { COND_SOLO, COND_GREEN, COND_SHARED };

__device__ __forceinline__ unsigned int smid_now() {
    unsigned int s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// Victim chase, lane 0 only.  out[0] = globaltimer span (ns), out[1] = clock64 delta,
// out[2] = SM this chase ran on, out[3] = final idx (keeps the chain live).
__global__ void chase_kernel(const uint32_t* __restrict__ arr, size_t n, long long* out, int n_hops) {
    if (threadIdx.x != 0) return;
    const volatile uint32_t* varr = arr;
    const unsigned int sm = smid_now();
    unsigned long long g0, g1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0) :: "memory");
    const long long c0 = clock64();
    uint32_t idx = 0;
    #pragma unroll 1
    for (int r = 0; r < n_hops; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(varr + idx) : "memory");
        idx = v;
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1) : "r"(idx) : "memory");
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) : "r"(idx) : "memory");
    out[0] = (long long)(g1 - g0);
    out[1] = c1 - c0;
    out[2] = (long long)sm;
    out[3] = (long long)idx;
    (void)n;
}

// The other kernel: same chase, result discarded.
__global__ void dummy_kernel(const uint32_t* __restrict__ arr, size_t n, int n_hops) {
    if (threadIdx.x != 0) return;
    const volatile uint32_t* varr = arr;
    uint32_t idx = 0;
    #pragma unroll 1
    for (int r = 0; r < n_hops; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(varr + idx) : "memory");
        idx = v;
    }
    (void)n;
}

// Reports the SM a single-thread probe lands on.
__global__ void smid_kernel(int* out) {
    if (threadIdx.x == 0) out[0] = (int)smid_now();
}

// Warms an array with ld.global.cg.
__global__ void warm_kernel(const uint32_t* __restrict__ arr, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(arr + i) : "memory");
        asm volatile("" :: "r"(v) : "memory");
    }
}

// Single-cycle chain: Fisher-Yates permutation h, then next[h[i]] = h[i+1].
static std::vector<uint32_t> build_chain(size_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> h(n), next(n);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = n - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < n; ++i) next[h[i]] = h[(i + 1) % n];
    return next;
}

static uint32_t* upload_chain(size_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> ch = build_chain(n, rng);
    uint32_t* d = nullptr;
    CK(cudaMalloc(&d, n * sizeof(uint32_t)));
    CK(cudaMemcpy(d, ch.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return d;
}

// Two disjoint green contexts; the first requested size the driver accepts wins.
static bool setup_green(cudaStream_t& sa, cudaStream_t& sb, int& sm_each) {
    CUdevice dev;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return false;
    CUdevResource full{}, groups[2], remaining{};
    if (cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return false;
    const unsigned int candidates[] = { 66, 64, 56, 48, 40, 32 };
    for (unsigned int t : candidates) {
        unsigned int n_groups = 2;
        if (cuDevSmResourceSplitByCount(groups, &n_groups, &full, &remaining, 0, t) != CUDA_SUCCESS || n_groups < 2)
            continue;
        CUdevResourceDesc da{}, db{};
        CUgreenCtx ga, gb;
        CUstream ua, ub;
        if (cuDevResourceGenerateDesc(&da, &groups[0], 1) || cuDevResourceGenerateDesc(&db, &groups[1], 1) ||
            cuGreenCtxCreate(&ga, da, dev, CU_GREEN_CTX_DEFAULT_STREAM) ||
            cuGreenCtxCreate(&gb, db, dev, CU_GREEN_CTX_DEFAULT_STREAM) ||
            cuGreenCtxStreamCreate(&ua, ga, CU_STREAM_NON_BLOCKING, 0) ||
            cuGreenCtxStreamCreate(&ub, gb, CU_STREAM_NON_BLOCKING, 0))
            continue;
        sa = (cudaStream_t)ua;
        sb = (cudaStream_t)ub;
        sm_each = (int)t;
        return true;
    }
    return false;
}

struct Trial { long long span, clk; unsigned smid; };

// Warm A on sA and B on sB, then chase A on sA with the dummy on sB at the same time.
static Trial run_pair(cudaStream_t sA, cudaStream_t sB, uint32_t* A, uint32_t* B, size_t n,
                      long long* dA, long long* dB) {
    warm_kernel<<<WARM_BLOCKS, 256, 0, sA>>>(A, n);
    CK(cudaStreamSynchronize(sA));
    warm_kernel<<<WARM_BLOCKS, 256, 0, sB>>>(B, n);
    CK(cudaStreamSynchronize(sB));
    chase_kernel<<<1, 32, 0, sA>>>(A, n, dA, N_HOPS);
    dummy_kernel<<<1, 32, 0, sB>>>(B, n, N_HOPS);
    CK(cudaDeviceSynchronize());
    long long h[4];
    CK(cudaMemcpy(h, dA, sizeof(h), cudaMemcpyDeviceToHost));
    return { h[0], h[1], (unsigned)h[2] };
}

// Warm A, then chase A alone.
static Trial run_solo(cudaStream_t sA, uint32_t* A, size_t n, long long* dA) {
    warm_kernel<<<WARM_BLOCKS, 256, 0, sA>>>(A, n);
    CK(cudaStreamSynchronize(sA));
    chase_kernel<<<1, 32, 0, sA>>>(A, n, dA, N_HOPS);
    CK(cudaStreamSynchronize(sA));
    long long h[4];
    CK(cudaMemcpy(h, dA, sizeof(h), cudaMemcpyDeviceToHost));
    return { h[0], h[1], (unsigned)h[2] };
}

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[(size_t)(p * (v.size() - 1))];
}

static void report(const char* name, const std::vector<double>& span) {
    double mean = std::accumulate(span.begin(), span.end(), 0.0) / span.size();
    double p50 = percentile(span, 0.50), p99 = percentile(span, 0.99);
    printf("%-8s n=%zu mean=%.0f p50=%.0f p90=%.0f p99=%.0f max=%.0f  p99/p50=%.2f\n", name, span.size(), mean,
           p50, percentile(span, 0.90), p99, percentile(span, 1.0), p99 / p50);
}

int main(int argc, char** argv) {
    int seed = 1;
    for (int a = 1; a + 1 < argc; a += 2)
        if (!strcmp(argv[a], "--seed")) seed = atoi(argv[a + 1]);
    fprintf(stderr, "pid=%d\n", (int)getpid());

    CK(cudaFree(0));
    const size_t n = (ARR_MB << 20) / sizeof(uint32_t);
    std::mt19937_64 rng(12345);
    uint32_t* A = upload_chain(n, rng);
    uint32_t* B = upload_chain(n, rng);
    long long *dA, *dB;
    CK(cudaMalloc(&dA, 4 * sizeof(long long)));
    CK(cudaMalloc(&dB, 4 * sizeof(long long)));

    cudaStream_t gA = nullptr, gB = nullptr;
    int sm_each = 0;
    const bool green = setup_green(gA, gB, sm_each);
    cudaStream_t pA, pB;
    CK(cudaStreamCreate(&pA));
    CK(cudaStreamCreate(&pB));
    if (green) printf("# mode=GREEN sm_each=%d\n", sm_each);
    else       printf("# mode=FAILED\n");
    printf("# seed=%d\n", seed);
    printf("condition\ttrial\tspan_ns\tclk_delta\tsmid_A\n");

    // Randomized interleaving: 500 trials per condition, shuffled with mt19937(seed).
    // If green contexts failed, only SOLO and SHARED are scheduled.
    std::vector<int> sched;
    for (int t = 0; t < TRIALS; ++t) {
        sched.push_back(COND_SOLO);
        if (green) sched.push_back(COND_GREEN);
        sched.push_back(COND_SHARED);
    }
    std::mt19937 gen((unsigned)seed);
    std::shuffle(sched.begin(), sched.end(), gen);

    std::vector<double> solo, green_span, shared;
    char stop_path[64];
    snprintf(stop_path, sizeof stop_path, "/tmp/smcheck_stop_%d", (int)getpid());
    for (size_t i = 0; i < sched.size(); ++i) {
        if (i % 50 == 0) {
            if (FILE* f = fopen(stop_path, "r")) {
                fclose(f);
                printf("# ABORT: stop flag found\n");
                fflush(stdout);
                exit(2);
            }
        }
        const int c = sched[i];
        Trial r{};
        if (c == COND_SOLO) {
            r = run_solo(pA, A, n, dA);
            solo.push_back((double)r.span);
            printf("SOLO\t%zu\t%lld\t%lld\t%u\n", i, r.span, r.clk, r.smid);
        } else if (c == COND_GREEN) {
            r = run_pair(gA, gB, A, B, n, dA, dB);
            green_span.push_back((double)r.span);
            printf("GREEN\t%zu\t%lld\t%lld\t%u\n", i, r.span, r.clk, r.smid);
        } else {
            r = run_pair(pA, pB, A, B, n, dA, dB);
            shared.push_back((double)r.span);
            printf("SHARED\t%zu\t%lld\t%lld\t%u\n", i, r.span, r.clk, r.smid);
        }
        fflush(stdout);
    }

    printf("# analysis (span_ns)\n");
    report("SOLO", solo);
    if (green) report("GREEN", green_span);
    report("SHARED", shared);
    if (green) {
        const double ratio = percentile(green_span, 0.99) / percentile(green_span, 0.50);
        if (ratio > 1.5) printf("WARN: heavy tail detected — possible SM sharing (GREEN p99/p50 = %.2f)\n", ratio);
    }

    cudaFree(A); cudaFree(B); cudaFree(dA); cudaFree(dB);
    cudaStreamDestroy(pA); cudaStreamDestroy(pB);
    if (green) { cudaStreamDestroy(gA); cudaStreamDestroy(gB); }
    return 0;
}
