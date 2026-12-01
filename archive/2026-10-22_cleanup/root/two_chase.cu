// two_chase.cu — two pointer-chase victims on disjoint green contexts, full S_A x S_B grid.
// Build (cluster): nvcc -O2 -arch=sm_90 -std=c++17 -lcuda two_chase.cu -o two_chase
// Standalone.  Falls back to two streams on the primary context (prints NO_GREEN) if green fails.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#define CK(x)  do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)
#define CKL(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { \
    const char* _s = "?"; cuGetErrorString(_r, &_s); \
    fprintf(stderr, "CU error %s:%d  %s\n", __FILE__, __LINE__, _s); exit(1); } } while (0)

static const int N_HOPS = 1024;   // timed hops per chase; p50 is taken over these

// Clock read ordered after dep, so each read waits for the load that produced dep.
__device__ __forceinline__ long long clk_dep(uint32_t dep) {
    long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) : "r"(dep) : "memory");
    return c;
}

// Touch every element once with ld.global.cg so the timed chase starts from an L2-warm array.
__global__ void warm(const uint32_t* __restrict__ arr, size_t n, uint32_t* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(arr + i) : "memory");
        acc ^= v;
    }
    if (acc == 0xdeadbeefu) *sink = acc;   // keep the loads alive
}

// Single warp, single block; only thread 0 chases.
// out[1..N_HOPS] = per-hop cycles (sorted in place), out[0] = p50 cycles.
__global__ void chase(const uint32_t* __restrict__ arr, int n_hops, long long* out) {
    if (threadIdx.x != 0) return;
    uint32_t idx = 0;
    for (int r = 0; r < n_hops; ++r) {
        long long t0 = clk_dep(idx);
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(arr + idx) : "memory");
        long long t1 = clk_dep(v);
        out[1 + r] = t1 - t0;
        idx = v;
    }
    long long* s = out + 1;
    for (int i = 1; i < n_hops; ++i) {          // insertion sort in global memory
        long long k = s[i];
        int j = i - 1;
        while (j >= 0 && s[j] > k) { s[j + 1] = s[j]; --j; }
        s[j + 1] = k;
    }
    out[0] = s[n_hops / 2];
}

struct Dev { uint32_t* arr; size_t n; long long* out; uint32_t* sink; };

static size_t elems_for_mb(size_t mb) { return ((mb << 20) / sizeof(uint32_t)) & ~(size_t)7; }

// Single-cycle pointer chain: Fisher-Yates permutation h, then next[h[i]] = h[i+1].
static std::vector<uint32_t> build_chain(size_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> h(n);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = (size_t)(rng() % (i + 1));
        std::swap(h[i], h[j]);
    }
    std::vector<uint32_t> next(n);
    for (size_t i = 0; i < n; ++i) next[h[i]] = h[(i + 1) % n];
    return next;
}

static Dev make_dev(const std::vector<uint32_t>& chain) {
    Dev d{};
    d.n = chain.size();
    CK(cudaMalloc(&d.arr, d.n * sizeof(uint32_t)));
    CK(cudaMemcpy(d.arr, chain.data(), d.n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d.out, (N_HOPS + 1) * sizeof(long long)));
    CK(cudaMalloc(&d.sink, sizeof(uint32_t)));
    return d;
}

static void free_dev(Dev& d) { cudaFree(d.arr); cudaFree(d.out); cudaFree(d.sink); }

static void launch_warm(const Dev& d, cudaStream_t s) {
    int blocks = (int)std::min<size_t>((d.n + 255) / 256, 528);
    warm<<<blocks, 256, 0, s>>>(d.arr, d.n, d.sink);
}

static void launch_chase(const Dev& d, cudaStream_t s) {
    chase<<<1, 32, 0, s>>>(d.arr, N_HOPS, d.out);
}

static double read_p50(const Dev& d) {
    long long p50 = 0;
    CK(cudaMemcpy(&p50, d.out, sizeof(long long), cudaMemcpyDeviceToHost));
    return (double)p50;
}

// Warm then chase one victim alone on its stream.
static double run_solo(const Dev& d, cudaStream_t s) {
    launch_warm(d, s);  CK(cudaStreamSynchronize(s));
    launch_chase(d, s); CK(cudaStreamSynchronize(s));
    return read_p50(d);
}

// Two disjoint green contexts, 66 SMs requested each.  The driver may refuse a split that is not
// a multiple of 8 on Hopper, so smaller candidates are tried.  Returns false on any failure.
static bool setup_green(cudaStream_t& sa, cudaStream_t& sb, int& sm_each) {
    CUdevice dev;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) return false;
    CUdevResource full{}, groups[2], remaining{};
    if (cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return false;

    const unsigned int candidates[] = { 66, 64, 56, 48, 40, 32 };
    bool split_ok = false;
    for (unsigned int t : candidates) {
        unsigned int n_groups = 2;
        if (cuDevSmResourceSplitByCount(groups, &n_groups, &full, &remaining, 0, t) == CUDA_SUCCESS &&
            n_groups >= 2) { split_ok = true; break; }
    }
    if (!split_ok) return false;

    CUdevResourceDesc da{}, db{};
    if (cuDevResourceGenerateDesc(&da, &groups[0], 1) != CUDA_SUCCESS) return false;
    if (cuDevResourceGenerateDesc(&db, &groups[1], 1) != CUDA_SUCCESS) return false;
    CUgreenCtx ga, gb;
    if (cuGreenCtxCreate(&ga, da, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return false;
    if (cuGreenCtxCreate(&gb, db, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return false;
    CUstream ua, ub;
    if (cuGreenCtxStreamCreate(&ua, ga, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return false;
    if (cuGreenCtxStreamCreate(&ub, gb, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) return false;

    sa = (cudaStream_t)ua;
    sb = (cudaStream_t)ub;
    sm_each = (int)groups[0].sm.smCount;   // actual group size, which may exceed the request
    return true;
}

int main() {
    CK(cudaFree(0));   // create the primary context before any driver-API call

    cudaStream_t sA = nullptr, sB = nullptr;
    int sm_each = 0;
    const bool green = setup_green(sA, sB, sm_each);
    if (!green) {
        CK(cudaStreamCreate(&sA));
        CK(cudaStreamCreate(&sB));
    }

    if (green) printf("# mode=GREEN  sm_each=%d\n", sm_each);
    else       printf("# mode=NO_GREEN  (two streams on the primary context)\n");
    printf("S_A_mb\tS_B_mb\tsolo_A\tsolo_B\tcoex_A\tcoex_B\n");

    const int sizes[] = { 5, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 45, 50 };
    const int NS = (int)(sizeof(sizes) / sizeof(sizes[0]));
    std::mt19937_64 rng(12345);

    // Separate buffers for the A and B roles, so S_A == S_B never puts both victims on one array.
    std::vector<Dev> devA(NS), devB(NS);
    for (int i = 0; i < NS; ++i) {
        devA[i] = make_dev(build_chain(elems_for_mb(sizes[i]), rng));
        devB[i] = make_dev(build_chain(elems_for_mb(sizes[i]), rng));
    }

    std::vector<double> solo_B(NS, -1.0);   // cached: each S_B solo is measured once
    for (int i = 0; i < NS; ++i) {
        const double solo_A = run_solo(devA[i], sA);
        for (int j = 0; j < NS; ++j) {
            if (solo_B[j] < 0.0) solo_B[j] = run_solo(devB[j], sB);

            launch_warm(devA[i], sA);
            launch_warm(devB[j], sB);
            CK(cudaStreamSynchronize(sA));
            CK(cudaStreamSynchronize(sB));
            launch_chase(devA[i], sA);    // no sync between the two chase launches
            launch_chase(devB[j], sB);
            CK(cudaDeviceSynchronize());

            printf("%d\t%d\t%.0f\t%.0f\t%.0f\t%.0f\n", sizes[i], sizes[j],
                   solo_A, solo_B[j], read_p50(devA[i]), read_p50(devB[j]));
            fflush(stdout);
        }
    }

    for (int i = 0; i < NS; ++i) { free_dev(devA[i]); free_dev(devB[i]); }
    CK(cudaStreamDestroy(sA));
    CK(cudaStreamDestroy(sB));
    return 0;
}
