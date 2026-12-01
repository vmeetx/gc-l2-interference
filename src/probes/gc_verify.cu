// gc_verify.cu -- verify that CUDA green contexts (a) restrict kernels to their SM partition,
// (b) give two partitions disjoint SM sets, and (c) actually run concurrently.
// Plain kernels only (no cuBLAS). One process. MPS must be off.
//
// Build (cluster, H100):  nvcc -O2 -arch=sm_90 -std=c++17 gc_verify.cu -o gc_verify -lcuda
// Build (laptop, sm_86):  nvcc -O2 -arch=sm_86 -std=c++17 gc_verify.cu -o gc_verify -lcuda
// Run:                    ./gc_verify [smA] [ms]      e.g. ./gc_verify 40 20   (laptop: ./gc_verify 4 20)
// smA: SMs requested for partition A (cc 9.0+: min 8, multiple of 8). B = the remainder.
// Exit 0 = PASS, 1 = FAIL or API error.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <set>
#include <algorithm>

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
    printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, s_ ? s_ : "?"); exit(1); } } while (0)
#define RT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)

typedef unsigned long long u64;

// Every block spins for `cycles` SM clocks and records its SM id and globaltimer start/end.
__global__ void spin_log(unsigned* smid, u64* t0, u64* t1, u64 cycles) {
    u64 a, b;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
    long long c0 = clock64();
    while ((u64)(clock64() - c0) < cycles) { }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b));
    if (threadIdx.x == 0) {
        unsigned s; asm("mov.u32 %0, %%smid;" : "=r"(s));
        smid[blockIdx.x] = s; t0[blockIdx.x] = a; t1[blockIdx.x] = b;
    }
}

struct Run {
    const char* name; CUcontext ctx; CUstream st; int nb;
    unsigned* d_s; u64 *d_t0, *d_t1;
    std::vector<unsigned> s; std::vector<u64> t0, t1;
};

static void alloc(Run& r) {
    CU(cuCtxSetCurrent(r.ctx));
    RT(cudaMalloc(&r.d_s, r.nb * sizeof(unsigned)));
    RT(cudaMalloc(&r.d_t0, r.nb * sizeof(u64)));
    RT(cudaMalloc(&r.d_t1, r.nb * sizeof(u64)));
}
static void launch(Run& r, u64 cycles) {
    CU(cuCtxSetCurrent(r.ctx));
    spin_log<<<r.nb, 128, 0, (cudaStream_t)r.st>>>(r.d_s, r.d_t0, r.d_t1, cycles);
    RT(cudaGetLastError());
}
static void collect(Run& r) {
    CU(cuCtxSetCurrent(r.ctx));
    CU(cuStreamSynchronize(r.st));
    r.s.resize(r.nb); r.t0.resize(r.nb); r.t1.resize(r.nb);
    RT(cudaMemcpy(r.s.data(), r.d_s, r.nb * sizeof(unsigned), cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(r.t0.data(), r.d_t0, r.nb * sizeof(u64), cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(r.t1.data(), r.d_t1, r.nb * sizeof(u64), cudaMemcpyDeviceToHost));
}
static std::set<unsigned> sms(const Run& r) { return std::set<unsigned>(r.s.begin(), r.s.end()); }
static void show(const Run& r, const std::set<unsigned>& S) {
    u64 a = *std::min_element(r.t0.begin(), r.t0.end()), b = *std::max_element(r.t1.begin(), r.t1.end());
    printf("  %-8s blocks %4d  distinct SMs %3zu  SM range [%u..%u]  span %.3f ms\n",
           r.name, r.nb, S.size(), *S.begin(), *S.rbegin(), (b - a) / 1e6);
}

int main(int argc, char** argv) {
    int smA = argc > 1 ? atoi(argv[1]) : 40;
    double ms = argc > 2 ? atof(argv[2]) : 20.0;
    CU(cuInit(0));
    int drv = 0; CU(cuDriverGetVersion(&drv));
    CUdevice dev; CU(cuDeviceGet(&dev, 0));
    char name[128]; CU(cuDeviceGetName(name, sizeof name, dev));
    int cc_maj, cc_min, khz;
    CU(cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CU(cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    CU(cuDeviceGetAttribute(&khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev));
    u64 cycles = (u64)(ms * khz);   // khz * ms = cycles
    printf("gc_verify: %s cc %d.%d  driver CUDA %d.%d  runtime built %d  smA requested %d  spin %.1f ms\n",
           name, cc_maj, cc_min, drv / 1000, (drv % 1000) / 10, CUDART_VERSION, smA, ms);

    // --- partition: A = smA SMs, B = remainder ---
    CUdevResource all, grp, rem; unsigned ng = 1;
    CU(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
    CU(cuDevSmResourceSplitByCount(&grp, &ng, &all, &rem, 0, (unsigned)smA));
    printf("  device SMs %u  -> A %u SMs (groups %u), B (remainder) %u SMs\n",
           all.sm.smCount, grp.sm.smCount, ng, rem.sm.smCount);
    CUdevResourceDesc dA, dB;
    CU(cuDevResourceGenerateDesc(&dA, &grp, 1));
    CU(cuDevResourceGenerateDesc(&dB, &rem, 1));
    CUgreenCtx gA, gB;
    CU(cuGreenCtxCreate(&gA, dA, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CU(cuGreenCtxCreate(&gB, dB, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUcontext cA, cB; CU(cuCtxFromGreenCtx(&cA, gA)); CU(cuCtxFromGreenCtx(&cB, gB));
    CUstream sA, sB;
    CU(cuGreenCtxStreamCreate(&sA, gA, CU_STREAM_NON_BLOCKING, 0));
    CU(cuGreenCtxStreamCreate(&sB, gB, CU_STREAM_NON_BLOCKING, 0));

    // --- control: same kernel on the primary context, unrestricted ---
    CUcontext cP; CU(cuDevicePrimaryCtxRetain(&cP, dev));
    CU(cuCtxSetCurrent(cP));
    CUstream sP; CU(cuStreamCreate(&sP, CU_STREAM_NON_BLOCKING));

    int nb = 4 * (int)all.sm.smCount;   // enough blocks to cover every SM if unrestricted
    Run P{"plain", cP, sP, nb}, A{"greenA", cA, sA, nb}, B{"greenB", cB, sB, nb};
    alloc(P); alloc(A); alloc(B);

    // warm-up (module load per context), then the measured launches
    launch(P, 1000); collect(P); launch(A, 1000); collect(A); launch(B, 1000); collect(B);
    launch(P, cycles); collect(P);                      // control, alone
    launch(A, cycles); launch(B, cycles);               // A and B back to back, async
    collect(A); collect(B);

    auto SP = sms(P), SA = sms(A), SB = sms(B);
    printf("results:\n"); show(P, SP); show(A, SA); show(B, SB);
    std::vector<unsigned> inter;
    std::set_intersection(SA.begin(), SA.end(), SB.begin(), SB.end(), std::back_inserter(inter));
    u64 a0 = *std::min_element(A.t0.begin(), A.t0.end()), a1 = *std::max_element(A.t1.begin(), A.t1.end());
    u64 b0 = *std::min_element(B.t0.begin(), B.t0.end()), b1 = *std::max_element(B.t1.begin(), B.t1.end());
    double ov = (double)((long long)std::min(a1, b1) - (long long)std::max(a0, b0));
    double frac = ov / (double)std::min(a1 - a0, b1 - b0);

    bool c0 = SP.size() == all.sm.smCount;
    bool c1 = SA.size() == grp.sm.smCount;
    bool c2 = SB.size() == rem.sm.smCount;
    bool c3 = inter.empty();
    bool c4 = frac > 0.9;
    printf("checks:\n");
    printf("  [%s] control uses all %u SMs (got %zu)\n", c0 ? "PASS" : "FAIL", all.sm.smCount, SP.size());
    printf("  [%s] A confined to its %u SMs (got %zu)\n", c1 ? "PASS" : "FAIL", grp.sm.smCount, SA.size());
    printf("  [%s] B confined to its %u SMs (got %zu)\n", c2 ? "PASS" : "FAIL", rem.sm.smCount, SB.size());
    printf("  [%s] A and B SM sets disjoint (shared %zu)\n", c3 ? "PASS" : "FAIL", inter.size());
    printf("  [%s] A and B ran concurrently (overlap %.1f%% of the shorter span)\n", c4 ? "PASS" : "FAIL", 100 * frac);
    bool ok = c0 && c1 && c2 && c3 && c4;
    printf("GC_VERIFY %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
