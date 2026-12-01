// ctx.cuh -- green-context partitions, streams, the launch wrapper and context assertion, mapped
// cross-context flags, and persisting-L2 set/reset/readback.
// The partition sequence and spin_log are copied from src/probes/gc_verify.cu (lines named below).
// Rules enforced here: cuInit + cuDeviceGet(0) only (no cudaSetDevice / cudaDeviceReset /
// cudaDeviceSynchronize anywhere); every launch goes through LAUNCH(part, ...), which asserts the
// current context is that partition's green context; cross-context flags live only in
// cudaHostAlloc(Portable|Mapped) memory with a device pointer taken in each context.
#pragma once
#include "common.cuh"
#include <vector>
#include <set>
#include <map>
#include <string>
#include <algorithm>
#include <cstddef>
#include <cstring>

typedef unsigned long long u64;

// ===== BEGIN VERBATIM spin_log (src/probes/gc_verify.cu lines 25-36) =====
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
// ===== END VERBATIM spin_log =====

struct Part {
    std::string name;
    CUgreenCtx g = nullptr;
    CUcontext ctx = nullptr;
    CUstream st = nullptr;
    unsigned req = 0, actual = 0;          // SMs requested / granted (resource smCount)
    std::vector<unsigned> smids;           // sorted distinct %smid seen by spin_log in this context
    cudaStream_t s() const { return (cudaStream_t)st; }
};

// Every green context this process created. LAUNCH refuses any other current context.
inline std::vector<CUcontext>& green_registry() { static std::vector<CUcontext> r; return r; }

inline void use(const Part& p) { CU(cuCtxSetCurrent(p.ctx)); }

inline void ctx_assert(const Part& p, const char* what) {
    CUcontext cur = nullptr;
    CU(cuCtxGetCurrent(&cur));
    auto& r = green_registry();
    bool ours = std::find(r.begin(), r.end(), cur) != r.end();
    if (!ours || cur != p.ctx)
        pairs_assert_fatal("CTX_LAUNCH", false,
                           std::string(what) + " current context is not green context " + p.name);
}

// The one launch wrapper: context assertion, the launch, then the launch-error check.
#define LAUNCH(part, ...) do { ctx_assert((part), #__VA_ARGS__); __VA_ARGS__; CK(cudaGetLastError()); } while (0)

struct Partitions {
    CUdevice dev = 0;
    unsigned dev_sms = 0;
    Part A, B, ALL;
    bool have_all = false;
};

// Partition A = smA SMs, B = remainder; optionally a third green context over all SMs.
inline void make_partitions(Partitions& P, CUdevice dev, unsigned smA, bool with_all) {
    P.dev = dev;
    // ===== BEGIN COPY src/probes/gc_verify.cu lines 86-100 (split, descs, green contexts, streams; unchanged) =====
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
    // ===== END COPY =====
    P.dev_sms = all.sm.smCount;
    P.A.name = "A"; P.A.g = gA; P.A.ctx = cA; P.A.st = sA; P.A.req = smA; P.A.actual = grp.sm.smCount;
    P.B.name = "B"; P.B.g = gB; P.B.ctx = cB; P.B.st = sB; P.B.req = all.sm.smCount - smA; P.B.actual = rem.sm.smCount;
    green_registry().push_back(cA);
    green_registry().push_back(cB);
    if (with_all) {   // pairs addition (gate_cublas): same desc/create/stream calls over the whole SM resource
        CUdevResourceDesc dAll;
        CU(cuDevResourceGenerateDesc(&dAll, &all, 1));
        CUgreenCtx gAll; CU(cuGreenCtxCreate(&gAll, dAll, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CUcontext cAll; CU(cuCtxFromGreenCtx(&cAll, gAll));
        CUstream sAll; CU(cuGreenCtxStreamCreate(&sAll, gAll, CU_STREAM_NON_BLOCKING, 0));
        P.ALL.name = "ALL"; P.ALL.g = gAll; P.ALL.ctx = cAll; P.ALL.st = sAll;
        P.ALL.req = all.sm.smCount; P.ALL.actual = all.sm.smCount;
        green_registry().push_back(cAll);
        P.have_all = true;
    }
}

// SM ids actually used by a context, measured with gc_verify's spin_log (4 blocks per device SM,
// so an unrestricted context would cover every SM). Returns the sorted distinct %smid list.
inline void measure_smids(Part& p, unsigned dev_sms, u64 cycles) {
    use(p);
    int nb = 4 * (int)dev_sms;
    unsigned* d_s; u64 *d_t0, *d_t1;
    CK(cudaMalloc(&d_s, nb * sizeof(unsigned)));
    CK(cudaMalloc(&d_t0, nb * sizeof(u64)));
    CK(cudaMalloc(&d_t1, nb * sizeof(u64)));
    LAUNCH(p, spin_log<<<nb, 128, 0, p.s()>>>(d_s, d_t0, d_t1, cycles));
    CU(cuStreamSynchronize(p.st));
    std::vector<unsigned> s(nb);
    CK(cudaMemcpy(s.data(), d_s, nb * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaFree(d_s)); CK(cudaFree(d_t0)); CK(cudaFree(d_t1));
    std::set<unsigned> S(s.begin(), s.end());
    p.smids.assign(S.begin(), S.end());
}

// ---- mapped cross-context flags -------------------------------------------------------------
// One cudaHostAlloc(Portable|Mapped) block; every field is accessed volatile on both sides.
struct Shared {
    volatile uint32_t go;            // permanently 1: the go gate of k_stressor / k_concurrent_hops
    volatile uint32_t stop;          // host -> aggressor kernels and the cuBLASLt thread
    volatile uint32_t agg_started;   // aggressor -> host (set by the aggressor's first stamp)
    volatile uint32_t vic_started;
    volatile u64 walk_t0;            // onset: k_concurrent_hops' gt_first_out (reporter walk start)
    volatile u64 agg_t0, agg_t1;     // cuBLASLt aggressor opening / closing stamps
    volatile u64 vic_t0, vic_t1;     // victim block stamps
    volatile u64 gate_t;             // onset gate release time (kernel aggressors)
    volatile uint32_t hp_done;       // set by the stamp after an hp block's last launch; ends the B clock probe
    volatile uint32_t pad0;
    volatile u64 misc[6];
};

struct Mapped {
    Shared* h = nullptr;
    std::map<CUcontext, char*> dptr;   // device address of h, taken in each context
    void alloc(const Part& first) {
        use(first);
        void* p = nullptr;
        CK(cudaHostAlloc(&p, sizeof(Shared), cudaHostAllocPortable | cudaHostAllocMapped));
        h = (Shared*)p;
        memset(p, 0, sizeof(Shared));
        h->go = 1u;
    }
    void map_into(const Part& p) {
        use(p);
        void* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, (void*)h, 0));
        dptr[p.ctx] = (char*)d;
    }
    // Device pointer (valid in part p's context) of a field of the Shared block.
    template <class T> T* dev(const Part& p, volatile T* field) const {
        auto it = dptr.find(p.ctx);
        if (it == dptr.end()) pairs_assert_fatal("MAPPED_PTR", false, "no device pointer for context " + p.name);
        return (T*)(it->second + ((const volatile char*)field - (const volatile char*)h));
    }
};

// ---- persisting L2 --------------------------------------------------------------------------
inline void persist_reset(const Part& p) {
    use(p);
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    CK(cudaCtxResetPersistingL2Cache());
}
inline void persist_set(const Part& p, size_t bytes) {
    use(p);
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
}
inline size_t persist_readback(const Part& p) {
    use(p);
    size_t v = 0;
    CK(cudaDeviceGetLimit(&v, cudaLimitPersistingL2CacheSize));
    return v;
}
// Access-policy window on p's stream: persisting hits, streaming misses.
inline float set_window(const Part& p, void* base, size_t bytes, size_t limit, size_t max_window) {
    use(p);
    cudaStreamAttrValue a{};
    size_t nb = std::min(bytes, max_window);
    a.accessPolicyWindow.base_ptr = base;
    a.accessPolicyWindow.num_bytes = nb;
    a.accessPolicyWindow.hitRatio = nb ? std::min(1.0f, (float)((double)limit / (double)nb)) : 0.0f;
    a.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CK(cudaStreamSetAttribute(p.s(), cudaStreamAttributeAccessPolicyWindow, &a));
    return a.accessPolicyWindow.hitRatio;
}
