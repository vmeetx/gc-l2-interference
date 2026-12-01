// REPO HEADER (2026-10-22). Purpose: persistent co-run chase tool (two victims, green or NO_GREEN). Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda two_chase.cu -o two_chase
// Run: ./two_chase --duration-sec D --burst-mark-sec B --seed S. Supersedes: _archive/root/two_chase.cu.
// two_chase.cu — persistent burst sampler: two pointer-chase victims in two green contexts.
// Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda two_chase.cu -o two_chase
// Run:   ./two_chase --duration-sec D --burst-mark-sec B --seed S   (NO_GREEN if green fails)
#include <cuda.h>
#include <cuda_runtime.h>
#include <time.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <random>
#include <utility>
#include <vector>
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)
static const int OUT_LEN = 5;                       // [0]=gt_start [1]=gt_end [2]=clk_start [3]=clk_end [4]=unused
static const int SIZES_MB[] = { 5, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 35, 40, 45, 50 };
static const int NS = 17, SENT_MB = 4, WARM_BLOCKS = 264;
static const size_t CHUNK = (1u << 20) / sizeof(float);   // 1 MiB in floats
enum Type { SOLO_A, SOLO_B, COEX, SENT_SOLO, SENT_COEX };
enum Order { ORD_ABWARMA, ORD_INT, ORD_NA };
static const char* TYPE_NAME[] = { "SOLO_A", "SOLO_B", "COEX", "SENT_SOLO", "SENT_COEX" };
static const char* ORDER_NAME[] = { "ABwarmA", "INTERLEAVED", "NA" };
// Timer reads ordered after dep, so they wait for the last load of the chase.
__device__ __forceinline__ unsigned long long gtimer_dep(uint32_t dep) {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "r"(dep) : "memory"); return t; }
__device__ __forceinline__ long long clock_dep(uint32_t dep) {
    long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) : "r"(dep) : "memory"); return c; }
__global__ void warm_array(const float* __restrict__ arr, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(arr + i) : "memory");
        asm volatile("" : "+f"(v) : : "memory");
    }
}
// Block c touches 1 MiB chunk c of A, then chunk c of B.
__global__ void warm_interleaved(const float* __restrict__ a, size_t na, const float* __restrict__ b, size_t nb) {
    size_t nca = (na + CHUNK - 1) / CHUNK, ncb = (nb + CHUNK - 1) / CHUNK;
    size_t nc = nca > ncb ? nca : ncb;
    for (size_t c = blockIdx.x; c < nc; c += gridDim.x) {
        for (int w = 0; w < 2; ++w) {
            const float* p = w ? b : a;
            size_t n = w ? nb : na, base = c * CHUNK;
            if (base < n) {
                size_t end = (base + CHUNK < n) ? base + CHUNK : n;
                for (size_t i = base + threadIdx.x; i < end; i += blockDim.x) {
                    float v;
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p + i) : "memory");
                    asm volatile("" : "+f"(v) : : "memory");
                }
            }
            __syncthreads();
        }
    }
}
__global__ void stream_partner(const float* __restrict__ arr, size_t n, int iters) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int it = 0; it < iters; ++it) {
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(arr + i) : "memory");
            asm volatile("" : "+f"(v) :: "memory");
        }
    }
}
// One warp, lane 0 only.  gt_start/gt_end bracket the whole n_hops loop; the two timer reads are
// ordered before and after the chase, so the span covers the whole chase.
__global__ void chase(const uint32_t* arr, int n_hops, long long* out) {
    if (threadIdx.x != 0) return;
    const volatile uint32_t* varr = arr;
    unsigned long long g0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0) :: "memory");
    const long long c0 = clock64();
    uint32_t idx = 0;
    #pragma unroll 1
    for (int r = 0; r < n_hops; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(varr + idx) : "memory");
        idx = v;
    }
    out[0] = (long long)g0;                  // gt_start
    out[1] = (long long)gtimer_dep(idx);     // gt_end, ordered after the last load
    out[2] = c0;                             // clk_start
    out[3] = clock_dep(idx);                 // clk_end
    out[4] = 0;                              // unused
}
struct Dev { uint32_t* arr = nullptr; size_t n = 0; int n_hops = 0; long long* out = nullptr; };
struct Rec { double p50 = NAN; long long clk = 0, gt = 0; };   // p50 = median per-hop SM cycles
struct Unit { int iA, iB, type, order; };
struct Ctx { std::vector<Dev> dA, dB; Dev dS, dP; cudaStream_t sA = nullptr, sB = nullptr; double clk_hz = 0.0; };
// Single-cycle chain: Fisher-Yates permutation h, then next[h[i]] = h[i+1].
static std::vector<uint32_t> build_chain(size_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> h(n), next(n);
    for (size_t i = 0; i < n; ++i) h[i] = (uint32_t)i;
    for (size_t i = n - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < n; ++i) next[h[i]] = h[(i + 1) % n];
    return next;
}
static Dev make_dev(size_t bytes, std::mt19937_64& rng) {
    Dev d;
    d.n = (bytes / sizeof(uint32_t)) & ~(size_t)7;
    d.n_hops = (int)d.n;                              // one full traversal of the chain
    std::vector<uint32_t> ch = build_chain(d.n, rng);
    CK(cudaMalloc(&d.arr, d.n * sizeof(uint32_t)));
    CK(cudaMemcpy(d.arr, ch.data(), d.n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d.out, OUT_LEN * sizeof(long long)));
    return d;
}
static void free_dev(Dev& d) { cudaFree(d.arr); cudaFree(d.out); }
static void run_warm(const Dev& d, cudaStream_t s) { warm_array<<<WARM_BLOCKS, 256, 0, s>>>((const float*)d.arr, d.n); }
static void run_chase(const Dev& d, cudaStream_t s) { chase<<<1, 32, 0, s>>>(d.arr, d.n_hops, d.out); }
static Rec read_rec(const Dev& d, double clk_hz) {
    long long h[OUT_LEN];
    CK(cudaMemcpy(h, d.out, sizeof(h), cudaMemcpyDeviceToHost));
    Rec r;
    r.gt = h[1] - h[0];
    r.clk = h[3] - h[2];
    r.p50 = (double)r.gt * (clk_hz / 1e9) / d.n_hops;   // mean SM cycles per hop over the whole chase
    return r;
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
static void print_uuid(CUdevice dev) {
    CUuuid u;
    if (cuDeviceGetUuid(&u, dev) != CUDA_SUCCESS) { printf("unknown"); return; }
    printf("GPU-");
    for (int i = 0; i < 16; ++i) printf("%02x%s", (unsigned char)u.bytes[i], (i == 3 || i == 5 || i == 7 || i == 9) ? "-" : "");
}
static void run_unit(Ctx& c, const Unit& u, Rec& ra, Rec& rb) {
    if (u.type == COEX) {
        const Dev& a = c.dA[u.iA];
        const Dev& b = c.dB[u.iB];
        if (u.order == ORD_ABWARMA) {                  // warm B, then A: A is resident at chase start
            run_warm(b, c.sB); CK(cudaStreamSynchronize(c.sB));
            run_warm(a, c.sA); CK(cudaStreamSynchronize(c.sA));
        } else {
            warm_interleaved<<<WARM_BLOCKS, 256, 0, c.sA>>>((const float*)a.arr, a.n, (const float*)b.arr, b.n);
            CK(cudaStreamSynchronize(c.sA));
        }
        run_chase(a, c.sA);                            // no sync between the two chase launches
        run_chase(b, c.sB);
        CK(cudaDeviceSynchronize());
        ra = read_rec(a, c.clk_hz);
        rb = read_rec(b, c.clk_hz);
    } else if (u.type == SENT_COEX) {
        run_warm(c.dS, c.sA); CK(cudaStreamSynchronize(c.sA));
        stream_partner<<<WARM_BLOCKS, 256, 0, c.sB>>>((const float*)c.dP.arr, c.dP.n, 200);
        run_chase(c.dS, c.sA);                         // launched right after the partner, no sync between
        CK(cudaDeviceSynchronize());
        ra = read_rec(c.dS, c.clk_hz);
    } else {                                           // SOLO_A, SOLO_B, SENT_SOLO
        const Dev& d = (u.type == SOLO_A) ? c.dA[u.iA] : (u.type == SOLO_B) ? c.dB[u.iB] : c.dS;
        cudaStream_t s = (u.type == SOLO_B) ? c.sB : c.sA;
        run_warm(d, s); CK(cudaStreamSynchronize(s));
        run_chase(d, s); CK(cudaStreamSynchronize(s));
        if (u.type == SOLO_B) rb = read_rec(d, c.clk_hz);
        else                  ra = read_rec(d, c.clk_hz);
    }
}
static long long now_ns(clockid_t clk) {
    timespec ts;
    clock_gettime(clk, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
// GPU gate: launch a 1-thread probe that reads %smid, then check pmon for SM activity from other PIDs.
__device__ unsigned int g_smid;
__global__ void smid_probe() { unsigned int s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); g_smid = s; }
static void gpu_gate() {
    smid_probe<<<1, 1>>>();
    CK(cudaDeviceSynchronize());
    unsigned int smid = 0;
    CK(cudaMemcpyFromSymbol(&smid, g_smid, sizeof(smid)));
    const char* cvd = getenv("CUDA_VISIBLE_DEVICES");
    const int phys = cvd ? atoi(cvd) : 0;           // physical index (first entry if a list)
    char cmd[128];
    snprintf(cmd, sizeof cmd, "nvidia-smi pmon -i %d -s u -c 3", phys);
    FILE* f = popen(cmd, "r");
    if (!f) { fprintf(stderr, "ABORT: GPU not clean (nvidia-smi unavailable)\n"); exit(1); }
    char line[512];
    const int me = (int)getpid();
    bool dirty = false;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        int gpu, pid, sm;
        char type[16];
        if (sscanf(line, "%d %d %15s %d", &gpu, &pid, type, &sm) == 4 && pid != me && sm > 0) {
            fprintf(stderr, "  pid %d on GPU %d sm=%d\n", pid, gpu, sm);
            dirty = true;
        }
    }
    pclose(f);
    if (dirty) { fprintf(stderr, "ABORT: GPU not clean\n"); exit(1); }
    printf("# gate: clean on GPU %d (probe smid=%u)\n", phys, smid);
}

int main(int argc, char** argv) {
    gpu_gate();
    double duration = 120.0, mark = 3.0;
    int seed = 1;
    for (int a = 1; a + 1 < argc; a += 2) {
        if (!strcmp(argv[a], "--duration-sec")) duration = atof(argv[a + 1]);
        else if (!strcmp(argv[a], "--burst-mark-sec")) mark = atof(argv[a + 1]);
        else if (!strcmp(argv[a], "--seed")) seed = atoi(argv[a + 1]);
    }
    CK(cudaFree(0));                                   // one context for the whole run
    int dev_id = 0, khz = 0;
    CK(cudaGetDevice(&dev_id));
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev_id));
    CUdevice dev;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) { fprintf(stderr, "cuCtxGetDevice failed\n"); return 1; }
    Ctx c;
    c.clk_hz = (double)khz * 1000.0;
    int sm_each = 0;
    const bool green = setup_green(c.sA, c.sB, sm_each);
    if (!green) {
        CK(cudaStreamCreate(&c.sA));
        CK(cudaStreamCreate(&c.sB));
        sm_each = 0;
    }
    printf("# mode=%s sm_each=%d\n# seed=%d duration_sec=%.1f burst_mark_sec=%.1f\n# gpu_uuid=",
           green ? "GREEN" : "NO_GREEN", sm_each, seed, duration, mark);
    print_uuid(dev);
    printf("\n# sizes_mb=");
    for (int i = 0; i < NS; ++i) printf("%s%d", i ? "," : "", SIZES_MB[i]);
    printf("\n# cal_sm_clock_hz=%.0f n_hops=per_array\n", c.clk_hz);
    printf("unit_idx\ti_A\ti_B\tS_A_mb\tS_B_mb\ttype\twarm_order\tp50_A\tp50_B\tclk_delta\tgt_delta\tt_start_ns\tt_end_ns\n");
    fflush(stdout);
    std::mt19937_64 chain_rng((uint64_t)seed);
    c.dA.resize(NS);
    c.dB.resize(NS);
    for (int i = 0; i < NS; ++i) {                     // separate buffers for the A and B roles
        c.dA[i] = make_dev((size_t)SIZES_MB[i] << 20, chain_rng);
        c.dB[i] = make_dev((size_t)SIZES_MB[i] << 20, chain_rng);
    }
    c.dS = make_dev((size_t)SENT_MB << 20, chain_rng);
    c.dP = make_dev((size_t)1 << 20, chain_rng);      // 1 MiB partner for SENT_COEX
    // 30 units per (i_A, i_B, type), shuffled; COEX warm order 50/50; a sentinel pair after every 8 real units.
    std::mt19937 gen_ord((unsigned)seed);
    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<Unit> units;
    const int types[] = { SOLO_A, SOLO_B, COEX };
    for (int a = 0; a < NS; ++a)
        for (int b = 0; b < NS; ++b)
            for (int t : types)
                for (int k = 0; k < 30; ++k) units.push_back({ a, b, t, t == COEX ? coin(gen_ord) : ORD_NA });
    std::mt19937 gen_shuf((unsigned)seed + 1);
    std::shuffle(units.begin(), units.end(), gen_shuf);
    std::vector<Unit> plan;
    for (size_t k = 0; k < units.size(); ++k) {
        plan.push_back(units[k]);
        if ((k + 1) % 8 == 0) { plan.push_back({ -1, -1, SENT_SOLO, ORD_NA }); plan.push_back({ -1, -1, SENT_COEX, ORD_NA }); }
    }
    const long long t_begin = now_ns(CLOCK_MONOTONIC);
    const long long t_stop = t_begin + (long long)(duration * 1e9);
    const long long mark_ns = (long long)(mark * 1e9);
    long long next_mark = t_begin;
    unsigned uidx = 0;
    double last_solo = NAN;
    for (bool done = false; !done;) {                  // repeat the shuffled plan until the duration ends
        for (const Unit& u : plan) {
            const long long now = now_ns(CLOCK_MONOTONIC);
            if (now >= t_stop) { done = true; break; }
            if (now >= next_mark) {                    // burst marks use realtime ns
                printf("# BURST_START t=%lld\n", now_ns(CLOCK_REALTIME));
                do next_mark += mark_ns; while (next_mark <= now);
            }
            Rec ra, rb;
            const long long t0 = now_ns(CLOCK_MONOTONIC);
            run_unit(c, u, ra, rb);
            const long long t1 = now_ns(CLOCK_MONOTONIC);
            double pB = rb.p50;
            if (u.type == SENT_SOLO) last_solo = ra.p50;
            if (u.type == SENT_COEX) pB = ra.p50 - last_solo;   // delta vs the paired solo
            const Rec& prim = (u.type == SOLO_B) ? rb : ra;
            const bool sent = u.type >= SENT_SOLO;
            printf("%u\t%d\t%d\t%d\t%d\t%s\t%s\t%.2f\t%.2f\t%lld\t%lld\t%lld\t%lld\n",
                   uidx++, u.iA, u.iB, sent ? SENT_MB : SIZES_MB[u.iA], sent ? 0 : SIZES_MB[u.iB],
                   TYPE_NAME[u.type], ORDER_NAME[u.order], ra.p50, pB, prim.clk, prim.gt, t0, t1);
            fflush(stdout);
        }
    }
    printf("# END t=%lld\n", now_ns(CLOCK_REALTIME));
    for (int i = 0; i < NS; ++i) { free_dev(c.dA[i]); free_dev(c.dB[i]); }
    free_dev(c.dS);
    free_dev(c.dP);
    CK(cudaStreamDestroy(c.sA));
    CK(cudaStreamDestroy(c.sB));
    return 0;
}
