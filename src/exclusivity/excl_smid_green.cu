// REPO HEADER (2026-10-22). excl_smid_green.cu: %smid placement vs CUDA green contexts on H100 SXM (sm_90, CUDA 12.8).
// New experiment. Written without a local compile or GPU run (nvcc is not installed locally); compile and run on gpu02.
// Build: nvcc -O2 -arch=sm_90 -std=c++17 excl_smid_green.cu -o excl_smid_green -lcuda -lnvidia-ml -DGIT_HASH=\"$(git rev-parse --short HEAD)\"
//   NO -rdc and NO dynamic parallelism: a loaded CDP module adds 2 shared SMs to every green context on 9.x.
// Run:   ./excl_smid_green --outdir <dir> [--seed <n>]
// Order: NVML gate -> §0 green bring-up + SM sets -> §M pre-flight monitor -> §1 -> §2 -> §3.
//   §0 runs before §M only because §M's sentinel targets come from §0's SM sets. §0 takes no timing.
// Exit:  0 ok | 1 usage or CUDA fatal | 3 foreign process on GPU | 4 monitor failed | 5 green-context setup failed
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifndef GIT_HASH
#define GIT_HASH "unknown"
#endif

// ── Tunables. Every latency-related number lives here. ───────────────────────
// PREEMPT_GAP_NS: >20 µs between consecutive hops = foreign time-slice. Rejected: tighter gap (reads scheduler jitter as preemption).
static const double PREEMPT_GAP_NS = 20000.0;
// WARM_BAND: |warm_p50 - ref| / ref > 3% flags a sample. Rejected: per-SM reference (≈1 sample per SM per 30 s).
static const double WARM_BAND = 0.03;
// MAX_FLAGGED: more flagged samples than this fails §M (and the mini-monitor). Rejected: zero tolerance (one bad 250 ms sample would fail a clean GPU).
static const int MAX_FLAGGED = 2;
static const double MISS_FRAC_MAX = 0.05;      // frac_miss above this flags a sample
static const int MON_SAMPLES = 120;            // 30 s at 250 ms
static const double MON_REF_SEC = 10.0;        // reference window: first 10 s of §M
static const int MINI_SAMPLES = 8;             // 2 s at 250 ms
static const int MINI_RETRIES = 3;             // retries after a failed mini-monitor attempt
static const int MINI_WAIT_S = 5;
static const int SENT_HOPS = 1024;
static const size_t SENT_BYTES = 4u << 20;     // sentinel: 4 MiB
static const size_t VICTIM_BYTES = 20u << 20; // victim: 20 MiB
static const int AGGR_L2_MULT = 2;             // aggressor = 2 x L2
static const int REPS = 5;                     // reps per condition per run
static const int SEC0_LAUNCHES = 1000;
static const int SEC1_REPS = 100;
static const unsigned long long SPIN_NS = 5000000ull;   // §1: 5 ms
static const int NUMA_PASSES = 9;
static const int NUMA_PAGES = 64;
static const double NUMA_MIN_GAP = 100.0;     // §2: inter-group gap below this = SKIPPED (do not guess)
static const int CHUNK_HOPS = 1024;           // victim reads globaltimer once per chunk (see victim_chase)
static const int MAX_BLK = 2048;              // launch width for pinned %smid launches
static const int MAX_SM = 256;                // %smid values are < 256 on every current part
static const int HIST_BINS = 4096;            // 1-cycle bins
static const int MODE_SMOOTH = 9;             // histogram box-filter width (bins)
static const double MODE_MIN_FRAC = 0.005;    // a mode must hold ≥0.5% of hops
static const int MODE_SEP = 20;               // modes closer than 20 cycles are merged
static const int READY_TIMEOUT_MS = 10000;
static const unsigned long long CLOCK_PROBE_NS = 10000000ull;

// ── Error macros ─────────────────────────────────────────────────────────────
// CK / CKL: copied from h100_verify_rev17.cu:44-48.
#define CK(x)  do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d  %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1); } } while(0)
#define CKL(x) do { CUresult _r=(x); if(_r!=CUDA_SUCCESS){ \
    const char* _s="?"; cuGetErrorString(_r,&_s); \
    fprintf(stderr,"CU driver error %s:%d  %s\n",__FILE__,__LINE__,_s); exit(1); } } while(0)
// CKG: green-context calls. Failure exits 5 (the documented green-setup code), not 1.
#define CKG(x) do { CUresult _r=(x); if(_r!=CUDA_SUCCESS){ \
    const char* _s="?"; cuGetErrorString(_r,&_s); \
    fprintf(stderr,"green-context error %s:%d  %s\n",__FILE__,__LINE__,_s); exit(5); } } while(0)
#define NK(x) do { nvmlReturn_t _n=(x); if(_n!=NVML_SUCCESS){ \
    fprintf(stderr,"NVML error %s:%d  %s\n",__FILE__,__LINE__,nvmlErrorString(_n)); exit(1); } } while(0)

// ── Device helpers ───────────────────────────────────────────────────────────
// %smid: sm_exclusion_check.cu:27-30 (smid_now).
__device__ __forceinline__ unsigned smid_now() {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}
// %globaltimer: sm_exclusion_check.cu:40.
// WHY: ns clock shared by all SMs, so overlap between blocks on different SMs is comparable. Rejected: clock64 (per-SM, not comparable).
__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
// ld.global.cg: h100_verify_rev17.cu:202-206. L1 bypassed, L2 cached.
__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// clock64 with data dependency: h100_verify_rev17.cu:209-213.
__device__ __forceinline__ uint64_t clk_dep(uint32_t dep) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep) : "memory");
    return t;
}
// st.global.cs sink: h100_verify_rev17.cu:218-220.
__device__ __forceinline__ void stcs(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// 8 dependent ld.cg hops: h100_verify_rev17.cu:224-234.
__device__ __forceinline__ uint32_t hop8(const uint32_t* a, uint32_t idx) {
    idx = ldcg(a + idx); idx = ldcg(a + idx); idx = ldcg(a + idx); idx = ldcg(a + idx);
    idx = ldcg(a + idx); idx = ldcg(a + idx); idx = ldcg(a + idx); idx = ldcg(a + idx);
    return idx;
}

// ── Host: pointer-chase arrays (h100_verify_rev17.cu:236-266) ────────────────
struct ChaseArr {
    uint32_t* d;
    size_t    n;
};
static ChaseArr chase_fill(size_t n_elems) {
    std::vector<uint32_t> h(n_elems);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = n_elems - 1; i > 0; --i) {
        size_t j = (size_t)rand() % (i + 1);
        std::swap(h[i], h[j]);
    }
    std::vector<uint32_t> chain(n_elems);
    for (size_t i = 0; i < n_elems; ++i)
        chain[h[i]] = h[(i + 1) % n_elems];
    size_t len = 0; uint32_t cur = chain[0];
    do { cur = chain[cur]; ++len; } while (cur != chain[0] && len <= n_elems);
    if (len != n_elems) { fprintf(stderr, "chase_fill: cycle length %zu != %zu\n", len, n_elems); exit(1); }
    ChaseArr ca{};
    ca.n = n_elems;
    CK(cudaMalloc(&ca.d, n_elems * sizeof(uint32_t)));
    CK(cudaMemcpy(ca.d, chain.data(), n_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return ca;
}

// ── Kernels ──────────────────────────────────────────────────────────────────

// §0: one block per SM logs its %smid.
__global__ void k_smid_log(unsigned* out) {
    if (threadIdx.x == 0) out[blockIdx.x] = smid_now();
}

// §1: spin for spin_ns of globaltimer, logging smid and start/end per block.
__global__ void k_spin_log(unsigned* smid_out, unsigned long long* gt_out, unsigned long long spin_ns) {
    if (threadIdx.x) return;
    const unsigned long long t0 = gtime();
    smid_out[blockIdx.x] = smid_now();
    gt_out[2 * blockIdx.x] = t0;
    while (gtime() - t0 < spin_ns) {}
    gt_out[2 * blockIdx.x + 1] = gtime();
}

// Clock probe: SM cycles per ns over CLOCK_PROBE_NS. out[0] = cycles, out[1] = ns.
__global__ void k_clock(unsigned long long* out) {
    if (threadIdx.x) return;
    const unsigned long long g0 = gtime();
    const uint64_t c0 = clk_dep(0u);
    while (gtime() - g0 < CLOCK_PROBE_NS) {}
    const uint64_t c1 = clk_dep((uint32_t)c0);
    out[0] = c1 - c0;
    out[1] = gtime() - g0;
}

// §M sentinel: warm the 4 MiB array with ld.ca (one warp), then time SENT_HOPS hops, one block per launch wins.
// Pin mechanism: 2048 single-warp blocks; a block wins only if its SM is selected in sel[] and it is the first to claim it.
// WHY one warp: a single thread's timing is not disturbed by other threads of the sentinel. Rejected: a full block (extra
//   warps add L1 and scheduler traffic to the measured SM).
__global__ void k_sentinel(const uint32_t* __restrict__ arr, size_t n, const uint8_t* sel, unsigned* claim,
                           unsigned* info, unsigned* lat, unsigned long long* gt) {
    __shared__ int s_win;
    if (threadIdx.x == 0) {
        const unsigned s = smid_now();
        s_win = (int)(sel[s] && atomicExch(&claim[s], 1u) == 0u);
        if (s_win) { info[0] = s; atomicAdd(&info[2], 1u); }
    }
    __syncthreads();
    if (!s_win) return;
    // Warm pass: one ld.ca per 32-byte sector (h100_verify_rev17.cu:463-474 k_warm pattern, one warp).
    uint32_t acc = 0;
    for (size_t s = threadIdx.x; s < n / 8; s += 32) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(arr + s * 8) : "memory");
        acc ^= v;
    }
    __syncwarp();
    if (threadIdx.x) return;
    uint32_t idx = 0;
    for (int h = 0; h < SENT_HOPS; ++h) {
        gt[h] = gtime();
        const uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx);
        const uint64_t t1 = clk_dep(idx);
        lat[h] = (unsigned)(t1 - t0);
    }
    if (acc == 0xDEADBEEFu) info[1] = acc;   // keeps the warm loop from being dead-code eliminated
}

// §2: cold single-touch probe. discard.global.L2 drops each page's line, then one ld.cg is timed.
__global__ void k_numa_probe(const uint32_t* pages, const uint8_t* sel, unsigned* claim,
                             unsigned* lat, unsigned* won) {
    __shared__ int s_win;
    if (threadIdx.x == 0) {
        const unsigned s = smid_now();
        s_win = (int)(sel[s] && atomicExch(&claim[s], 1u) == 0u);
        if (s_win) atomicAdd(won, 1u);
    }
    __syncthreads();
    if (!s_win || threadIdx.x) return;
    for (int p = 0; p < NUMA_PASSES; ++p) {
        for (int g = 0; g < NUMA_PAGES; ++g) {
            const uint32_t* addr = pages + (size_t)g * 1024;   // one 4 KB page per g
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(addr) : "memory");
            const uint64_t t0 = clk_dep((uint32_t)g);
            const uint32_t v = ldcg(addr);
            const uint64_t t1 = clk_dep(v);
            lat[p * NUMA_PAGES + g] = (unsigned)(t1 - t0);
        }
    }
}

// Victim body: one warp, lane 0 chases the full cycle (n hops), per-hop clock64, globaltimer per CHUNK_HOPS.
// WHY per-hop clock64 (not rev17's hop8 + one timer read): the spec asks for per-hop latency. Cost: the timer
//   read sits outside the timed pair. Rejected: hop8 (per-8-hop averages cannot be classified per hop).
__device__ void victim_chase(const uint32_t* arr, size_t n, uint32_t* lat, unsigned long long* chunk_gt,
                             uint32_t* go, uint32_t* ready) {
    atomicAdd(ready, 1u);
    while (atomicAdd(go, 0u) == 0u) {}
    uint32_t idx = 0;
    for (size_t h = 0; h < n; ++h) {
        if ((h & (CHUNK_HOPS - 1)) == 0) chunk_gt[h / CHUNK_HOPS] = gtime();
        const uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx);
        const uint64_t t1 = clk_dep(idx);
        lat[h] = (uint32_t)(t1 - t0);
    }
}

// Victim launch. sel == nullptr: free placement (grid 1, block 0 wins).
// sel != nullptr: %smid-pinned; the first block on a selected SM wins the claim.
__global__ void k_victim(const uint32_t* __restrict__ arr, size_t n, const uint8_t* sel, unsigned* claim,
                         uint32_t* lat, unsigned long long* chunk_gt, uint32_t* go, uint32_t* ready,
                         unsigned* blk_smid, unsigned long long* blk_gt, unsigned* blk_role) {
    __shared__ int s_win;
    const unsigned long long g0 = gtime();
    if (threadIdx.x == 0) {
        const unsigned s = smid_now();
        s_win = sel ? (int)(sel[s] && atomicExch(&claim[s], 1u) == 0u) : (int)(blockIdx.x == 0);
        blk_smid[blockIdx.x] = s;
        blk_role[blockIdx.x] = (unsigned)s_win;
        blk_gt[2 * blockIdx.x] = g0;
    }
    __syncthreads();
    if (!s_win) {
        if (threadIdx.x == 0) blk_gt[2 * blockIdx.x + 1] = gtime();
        return;
    }
    if (threadIdx.x) return;
    victim_chase(arr, n, lat, chunk_gt, go, ready);
    blk_gt[2 * blockIdx.x + 1] = gtime();
}

// Aggressor (k_stressor-style, rev17:1231-1265): 256 threads per winner block, hop8 until the host sets stop.
// sel == nullptr: free placement, grid = |set| blocks. sel != nullptr: one winner per selected SM.
__global__ void k_aggr(const uint32_t* __restrict__ arr, size_t n, const uint8_t* sel, unsigned* claim,
                       const volatile uint32_t* stop, uint32_t* go, uint32_t* ready,
                       unsigned long long* ts, uint32_t* sink,
                       unsigned* blk_smid, unsigned long long* blk_gt, unsigned* blk_role) {
    __shared__ int s_win;
    const unsigned long long g0 = gtime();
    if (threadIdx.x == 0) {
        const unsigned s = smid_now();
        s_win = sel ? (int)(sel[s] && atomicExch(&claim[s], 1u) == 0u) : 1;
        blk_smid[blockIdx.x] = s;
        blk_role[blockIdx.x] = (unsigned)s_win;
        blk_gt[2 * blockIdx.x] = g0;
        if (s_win) atomicAdd(ready, 1u);
    }
    __syncthreads();
    if (!s_win) {
        if (threadIdx.x == 0) blk_gt[2 * blockIdx.x + 1] = gtime();
        return;
    }
    if (threadIdx.x == 0) while (atomicAdd(go, 0u) == 0u) {}
    __syncthreads();
    atomicMin(&ts[0], gtime());
    uint32_t idx = (uint32_t)((((unsigned long long)blockIdx.x * 256ull + threadIdx.x) * 7919ull) % n);
    while (!*stop) idx = hop8(arr, (uint32_t)(idx % n));
    atomicMax(&ts[1], gtime());
    stcs(sink + blockIdx.x * 256 + threadIdx.x, idx);
    if (threadIdx.x == 0) blk_gt[2 * blockIdx.x + 1] = gtime();
}

// Warm pass for the victim (h100_verify_rev17.cu:463-474 k_warm, ld.ca).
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

// ── Host state ───────────────────────────────────────────────────────────────
struct Ctx {
    CUgreenCtx g;
    CUcontext  c;
    cudaStream_t s;
    std::vector<unsigned> sms;     // SM ids measured in §0 (identical on every launch, see sec0)
};
static Ctx gA, gB;                 // green partitions A (64 SMs) and B (remainder)
static CUcontext g_prim;           // primary context, used for the default-partition streams
static bool g_ctx_mode = false;    // §0 picks: false = runtime <<<>>> into the green stream; true = cuCtxSetCurrent first
static cudaStream_t sDefV, sDefA;  // default-partition streams: victim and aggressor (S2, S5)
static int g_dev = 0, g_nsm = 0;
static size_t g_l2 = 0;
static double g_clk_mhz = 0;
static char g_thr_str[64] = "n/a";
static std::string g_outdir;
static nvmlDevice_t g_nvml;
static uint32_t *h_go, *d_go, *h_stop, *d_stop, *h_rdy_a, *d_rdy_a, *h_rdy_v, *d_rdy_v;   // mapped pinned flags
static std::vector<unsigned> g_lo, g_hi;   // §2 groups: g_lo = lower mean latency (local), g_hi = higher
static bool g_numa_ok = false;

static FILE *fUtil, *fSamp, *fSum, *fThr, *fSets, *fBlk, *fOvl, *fNuma, *fCond;

static void enter_ctx(CUcontext c) {
    if (g_ctx_mode) CKL(cuCtxSetCurrent(c));
}

static void write_header(FILE* f, const char* what) {
    char host[256] = "?";
    gethostname(host, sizeof host);
    const char* cvd = getenv("CUDA_VISIBLE_DEVICES");
    fprintf(f, "# %s\n", what);
    fprintf(f, "# gpu_index=%d CUDA_VISIBLE_DEVICES=%s host=%s build=%s %s git=%s\n",
            g_dev, cvd ? cvd : "(unset)", host, __DATE__, __TIME__, GIT_HASH);
    fprintf(f, "# sm_clock_mhz=%.1f thr_far=%s\n", g_clk_mhz, g_thr_str);
}

// Opens a new file; "wx" makes it fail if the file exists (prior file-race bug).
static FILE* open_csv(const char* name, const char* what, const char* columns) {
    const std::string p = g_outdir + "/" + name;
    FILE* f = fopen(p.c_str(), "wx");
    if (!f) { perror(p.c_str()); exit(1); }
    write_header(f, what);
    fprintf(f, "%s\n", columns);
    return f;
}

static void alloc_flags() {
    CK(cudaHostAlloc((void**)&h_go, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_go, h_go, 0));
    CK(cudaHostAlloc((void**)&h_stop, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_stop, h_stop, 0));
    CK(cudaHostAlloc((void**)&h_rdy_a, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_rdy_a, h_rdy_a, 0));
    CK(cudaHostAlloc((void**)&h_rdy_v, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_rdy_v, h_rdy_v, 0));
    __atomic_store_n(h_go, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_stop, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_rdy_a, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_rdy_v, 0u, __ATOMIC_SEQ_CST);
}

static void reset_flags() {
    __atomic_store_n(h_go, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_stop, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_rdy_a, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(h_rdy_v, 0u, __ATOMIC_SEQ_CST);
}

static double measure_clock_mhz() {
    unsigned long long* d; unsigned long long h[2];
    CK(cudaMalloc(&d, 16));
    k_clock<<<1, 32>>>(d);
    CK(cudaGetLastError());
    CK(cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost));
    CK(cudaFree(d));
    return (double)h[0] / (double)h[1] * 1000.0;   // cycles/ns = GHz; x1000 = MHz
}

// ── NVML ─────────────────────────────────────────────────────────────────────
static void nvml_init() {
    NK(nvmlInit());
    char bus[32];
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, g_dev));
    NK(nvmlDeviceGetHandleByPciBusId(bus, &g_nvml));
}
// Number of compute PIDs on this GPU that are not us. Logs each one.
// WHY PCI bus id lookup: CUDA_VISIBLE_DEVICES renumbers GPUs, NVML does not. Rejected: index lookup (wrong GPU under remap).
static int nvml_foreign() {
    nvmlProcessInfo_t info[64];
    unsigned int n = 64;
    const nvmlReturn_t r = nvmlDeviceGetComputeRunningProcesses(g_nvml, &n, info);
    if (r == NVML_ERROR_INSUFFICIENT_SIZE) return 1000;   // too many to count: treat as foreign
    NK(r);
    int foreign = 0;
    const pid_t me = getpid();
    for (unsigned i = 0; i < n; ++i) {
        if ((pid_t)info[i].pid == me) continue;
        ++foreign;
        printf("foreign pid=%u used_mem=%llu\n", info[i].pid, info[i].usedGpuMemory);
    }
    return foreign;
}
static unsigned nvml_util() {
    nvmlUtilization_t u;
    NK(nvmlDeviceGetUtilizationRates(g_nvml, &u));
    return u.gpu;
}

// ── §0 green bring-up and SM sets ────────────────────────────────────────────
// Map the SM ids a partition uses: SEC0_LAUNCHES launches, one block per expected SM.
static bool map_ctx(const Ctx& c, int expect, std::vector<std::vector<unsigned>>& launches) {
    launches.clear();
    unsigned* d = nullptr;
    CK(cudaMalloc(&d, MAX_BLK * sizeof(unsigned)));
    std::vector<unsigned> h(expect);
    bool ok = true;
    for (int l = 0; l < SEC0_LAUNCHES && ok; ++l) {
        enter_ctx(c.c);
        k_smid_log<<<expect, 1, 0, c.s>>>(d);
        if (cudaGetLastError() != cudaSuccess) { ok = false; break; }
        if (cudaMemcpyAsync(h.data(), d, expect * sizeof(unsigned), cudaMemcpyDeviceToHost, c.s) != cudaSuccess ||
            cudaStreamSynchronize(c.s) != cudaSuccess) { ok = false; break; }
        std::vector<unsigned> u(h);
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        launches.push_back(u);
    }
    enter_ctx(g_prim);
    cudaFree(d);
    return ok;
}

// Path test: run the mapping and check (a) both sets non-empty, (b) disjoint, (c) identical on every launch.
// If the runtime launch path ignores the partition, (b) or (c) fails and the next path is tried.
static bool sec0_green(int expA, int expB) {
    std::vector<std::vector<unsigned>> la, lb;
    const char* path_name[2] = {"runtime <<<>>> into green stream", "cuCtxSetCurrent(green-derived) then <<<>>>"};
    for (int mode = 0; mode < 2; ++mode) {
        g_ctx_mode = (mode == 1);
        const bool ran = map_ctx(gA, expA, la) && map_ctx(gB, expB, lb);
        if (!ran) { printf("§0 path %d (%s): launch or copy error, trying next\n", mode, path_name[mode]); continue; }
        const std::vector<unsigned>& A0 = la[0];
        const std::vector<unsigned>& B0 = lb[0];
        std::set<unsigned> sa(A0.begin(), A0.end());
        int shared = 0;
        for (unsigned v : B0) if (sa.count(v)) ++shared;
        bool identical = true;
        for (const auto& u : la) if (u != A0) identical = false;
        for (const auto& u : lb) if (u != B0) identical = false;
        printf("§0 path %d (%s): |A|=%zu (expect %d) |B|=%zu (expect %d) shared=%d identical_every_launch=%s\n",
               mode, path_name[mode], A0.size(), expA, B0.size(), expB, shared, identical ? "yes" : "no");
        if (!A0.empty() && !B0.empty() && shared == 0 && identical) {
            gA.sms = A0;
            gB.sms = B0;
            printf("§0 chosen path: %s\n", path_name[mode]);
            return true;
        }
    }
    return false;
}

static void sec0_write_sets() {
    fSets = open_csv("sm_sets.csv", "§0 SM sets. thr_far not yet derived (§M runs after §0).",
                     "set,smid,launches_seen,launches_total");
    for (unsigned s : gA.sms) fprintf(fSets, "A,%u,%d,%d\n", s, SEC0_LAUNCHES, SEC0_LAUNCHES);
    for (unsigned s : gB.sms) fprintf(fSets, "B,%u,%d,%d\n", s, SEC0_LAUNCHES, SEC0_LAUNCHES);
    fclose(fSets);
}

static bool sec0_green_setup() {
    CUdevice dev;
    CKG(cuDeviceGet(&dev, g_dev));
    CUdevResource full{};
    CKG(cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM));
    // Field names as in the CUDA 12.8 cuda.h. If the compile fails here, check CUdevSmResource and rename.
    printf("§0 full device: smCount=%u minSmPartitionSize=%u smCoscheduledAlignment=%u\n",
           full.sm.smCount, full.sm.minSmPartitionSize, full.sm.smCoscheduledAlignment);
    // One group of 64 SMs plus the remainder (expect 68). minCount 64 is a multiple of 8, as Hopper requires.
    CUdevResource grp{}, rem{};
    unsigned int nGroups = 1;
    CKG(cuDevSmResourceSplitByCount(&grp, &nGroups, &full, &rem, 0, 64));
    CUdevResourceDesc dA{}, dB{};
    CKG(cuDevResourceGenerateDesc(&dA, &grp, 1));
    CKG(cuDevResourceGenerateDesc(&dB, &rem, 1));
    CUgreenCtx gcA, gcB;
    CKG(cuGreenCtxCreate(&gcA, dA, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CKG(cuGreenCtxCreate(&gcB, dB, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUcontext cA, cB;
    CKG(cuCtxFromGreenCtx(&cA, gcA));
    CKG(cuCtxFromGreenCtx(&cB, gcB));
    CUstream sA, sB;
    CKG(cuGreenCtxStreamCreate(&sA, gcA, CU_STREAM_NON_BLOCKING, 0));
    CKG(cuGreenCtxStreamCreate(&sB, gcB, CU_STREAM_NON_BLOCKING, 0));
    CUdevResource ra{}, rb{};
    CKG(cuGreenCtxGetDevResource(gcA, &ra, CU_DEV_RESOURCE_TYPE_SM));
    CKG(cuGreenCtxGetDevResource(gcB, &rb, CU_DEV_RESOURCE_TYPE_SM));
    gA.g = gcA; gA.c = cA; gA.s = (cudaStream_t)sA;
    gB.g = gcB; gB.c = cB; gB.s = (cudaStream_t)sB;
    printf("§0 green partitions: A=%u SMs, B=%u SMs (expect 64 and 68)\n", ra.sm.smCount, rb.sm.smCount);
    return sec0_green((int)ra.sm.smCount, (int)rb.sm.smCount);
}

// ── §M helpers ───────────────────────────────────────────────────────────────
struct Sample {
    double t_s = 0;
    int set = 0;
    unsigned target = 0, actual = 0, winners = 0;
    std::vector<unsigned> lat;
    std::vector<unsigned long long> gt;
};

struct SentBufs {
    ChaseArr arr;
    uint8_t* sel;
    unsigned* claim;
    unsigned* info;
    unsigned* lat;
    unsigned long long* gt;
};

struct Thr {
    int k = 0;
    int near_mode = -1, far_mode = -1, miss_mode = -1;
    int thr_near = 0, thr_far = 0, miss_split = 0;
    uint64_t total = 0;
};
static Thr g_thr;
static double g_ref[2] = {0, 0};   // per-set reference warm_p50 (§M, first 10 s)

// Modes of the sentinel histogram, then thresholds from the valleys between them.
// Classes: near hit < thr_near <= far hit < thr_far <= miss.  miss_split: near miss below it, far miss above it.
// If the top-3 modes are fewer than 3, the missing thresholds are the upper tail edge of the highest mode.
// WHY tail edge: a clean GPU with no miss mode must classify as zero misses. Rejected: the midpoint (l2+hbm)/2,
//   which the spec and REPO_REPORT B6 name as a defect.
static bool derive_thresholds(const std::vector<uint64_t>& hist, Thr& t) {
    const int NB = (int)hist.size();
    uint64_t total = 0;
    for (uint64_t v : hist) total += v;
    if (total == 0) return false;
    std::vector<double> sm(NB, 0.0);
    const int h = MODE_SMOOTH / 2;
    for (int i = 0; i < NB; ++i) {
        double s = 0; int c = 0;
        for (int j = std::max(0, i - h); j <= std::min(NB - 1, i + h); ++j) { s += (double)hist[j]; ++c; }
        sm[i] = s / c;
    }
    const double floor_cnt = MODE_MIN_FRAC * (double)total;
    struct Mode { int bin; double cnt; };
    std::vector<Mode> cand;
    for (int i = 0; i < NB; ++i) {
        if (sm[i] < floor_cnt) continue;
        bool is_max = true;
        for (int j = std::max(0, i - MODE_SEP); j <= std::min(NB - 1, i + MODE_SEP) && is_max; ++j)
            if (sm[j] > sm[i]) is_max = false;
        if (is_max) cand.push_back({i, sm[i]});
    }
    std::sort(cand.begin(), cand.end(), [](const Mode& a, const Mode& b) { return a.cnt > b.cnt; });
    std::vector<int> kept;
    for (const Mode& m : cand) {
        bool far_enough = true;
        for (int b : kept) if (std::abs(b - m.bin) <= MODE_SEP) far_enough = false;
        if (far_enough) kept.push_back(m.bin);
        if (kept.size() == 3) break;
    }
    if (kept.empty()) return false;
    std::sort(kept.begin(), kept.end());
    auto tail = [&](int b) { int i = b + 1; while (i < NB - 1 && sm[i] >= floor_cnt) ++i; return i; };
    auto valley = [&](int a, int b) { int best = a; for (int i = a; i <= b; ++i) if (sm[i] < sm[best]) best = i; return best; };
    t = Thr();
    t.total = total;
    t.k = (int)kept.size();
    t.near_mode = kept[0];
    if (t.k == 1) {
        t.thr_near = tail(kept[0]); t.thr_far = t.thr_near; t.miss_split = NB;
    } else if (t.k == 2) {
        t.far_mode = kept[1];
        t.thr_near = valley(kept[0], kept[1]); t.thr_far = tail(kept[1]); t.miss_split = NB;
    } else {
        t.far_mode = kept[1]; t.miss_mode = kept[2];
        t.thr_near = valley(kept[0], kept[1]); t.thr_far = valley(kept[1], kept[2]); t.miss_split = kept[2];
    }
    return true;
}

static int hop_class(unsigned x, const Thr& t) {
    if ((int)x < t.thr_near) return 0;   // near hit
    if ((int)x < t.thr_far) return 1;    // far hit
    if ((int)x < t.miss_split) return 2; // near miss
    return 3;                            // far miss
}

struct Met {
    double warm_p50 = 0, frac_far = 0, frac_miss = 0, max_gap = 0;
    int gaps = 0;
    bool nowin = false;
};
static Met metrics(const Sample& s) {
    Met m;
    if (!s.winners) { m.nowin = true; return m; }
    std::vector<unsigned> v = s.lat;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    m.warm_p50 = v[v.size() / 2];
    size_t far = 0, miss = 0;
    for (unsigned x : s.lat) {
        if ((int)x >= g_thr.thr_far) ++miss;
        else if ((int)x >= g_thr.thr_near) ++far;
    }
    m.frac_far = (double)far / s.lat.size();
    m.frac_miss = (double)miss / s.lat.size();
    for (size_t i = 0; i + 1 < s.gt.size(); ++i) {
        const double d = (double)(s.gt[i + 1] - s.gt[i]);
        if (d > m.max_gap) m.max_gap = d;
        if (d > PREEMPT_GAP_NS) ++m.gaps;
    }
    return m;
}

static bool flag_sample(const Met& m, int set, std::string& why) {
    why.clear();
    if (m.nowin) { why += "nowin;"; return true; }
    const double ref = g_ref[set];
    if (ref > 0 && std::fabs(m.warm_p50 - ref) / ref > WARM_BAND) why += "band;";
    if (m.frac_miss > MISS_FRAC_MAX) why += "miss;";
    if (m.max_gap > PREEMPT_GAP_NS) why += "gap;";
    return !why.empty();
}

// One sentinel sample on set `set` (0 = A, 1 = B), pinned to `target`.
static Sample sentinel_sample(SentBufs& b, int set, unsigned target, double t_s) {
    Sample s;
    s.t_s = t_s; s.set = set; s.target = target;
    const Ctx& c = set == 0 ? gA : gB;
    std::vector<uint8_t> one(MAX_SM, 0);
    one[target] = 1;
    enter_ctx(c.c);
    CK(cudaMemcpyAsync(b.sel, one.data(), MAX_SM, cudaMemcpyHostToDevice, c.s));
    CK(cudaMemsetAsync(b.claim, 0, MAX_SM * sizeof(unsigned), c.s));
    CK(cudaMemsetAsync(b.info, 0, 4 * sizeof(unsigned), c.s));
    k_sentinel<<<MAX_BLK, 32, 0, c.s>>>(b.arr.d, b.arr.n, b.sel, b.claim, b.info, b.lat, b.gt);
    CK(cudaGetLastError());
    s.lat.resize(SENT_HOPS);
    s.gt.resize(SENT_HOPS);
    unsigned info[4] = {0, 0, 0, 0};
    CK(cudaMemcpyAsync(s.lat.data(), b.lat, SENT_HOPS * sizeof(unsigned), cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(s.gt.data(), b.gt, SENT_HOPS * sizeof(unsigned long long), cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(info, b.info, sizeof info, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    s.actual = info[0];
    s.winners = info[2];
    return s;
}

static unsigned sentinel_target(int set, int idx) {
    const std::vector<unsigned>& v = set == 0 ? gA.sms : gB.sms;
    return v[idx % v.size()];
}

static void log_sample(FILE* f, const char* phase, const Sample& s, const Met& m, const std::string& why) {
    fprintf(f, "%s,%.3f,%d,%u,%u,%u,%.1f,%.4f,%.4f,%.0f,%d,%s\n", phase, s.t_s, s.set, s.target, s.actual,
            s.winners, m.warm_p50, m.frac_far, m.frac_miss, m.max_gap, m.gaps, why.c_str());
}

// §M main monitor: 30 s, one sample per 250 ms, NVML gate every 1 s. Exits 3 on a foreign PID, 4 on a failed gate.
static void main_monitor(SentBufs& b) {
    std::vector<Sample> ss;
    ss.reserve(MON_SAMPLES);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < MON_SAMPLES; ++i) {
        std::this_thread::sleep_until(t0 + std::chrono::milliseconds(250 * i));
        const double t = i * 0.25;
        if (i % 4 == 0) {
            const unsigned u = nvml_util();
            const int nf = nvml_foreign();
            fprintf(fUtil, "%.2f,%u,%d\n", t, u, nf);
            if (nf > 0) { fprintf(stderr, "§M: foreign process on GPU at t=%.2f s; exit 3\n", t); exit(3); }
        }
        const int set = i % 2;
        ss.push_back(sentinel_sample(b, set, sentinel_target(set, i / 2), t));
    }
    // Thresholds from the pooled sentinel histogram of this window.
    std::vector<uint64_t> hist(HIST_BINS, 0);
    for (const Sample& s : ss) if (s.winners) for (unsigned v : s.lat) hist[std::min<unsigned>(v, HIST_BINS - 1)]++;
    Thr t;
    if (!derive_thresholds(hist, t)) { fprintf(stderr, "§M: cannot derive thresholds (no histogram mode); exit 4\n"); exit(4); }
    g_thr = t;
    snprintf(g_thr_str, sizeof g_thr_str, "%d", g_thr.thr_far);
    // Reference per set: median warm_p50 over the first 10 s.
    // WHY per set: sentinel targets differ in latency by SM; a single reference flags the whole far set. Rejected: per-SM (too few samples).
    for (int set = 0; set < 2; ++set) {
        std::vector<double> r;
        for (const Sample& s : ss) if (s.set == set && s.t_s < MON_REF_SEC && s.winners) r.push_back(metrics(s).warm_p50);
        if (r.empty()) { fprintf(stderr, "§M: no reference samples for set %d; exit 4\n", set); exit(4); }
        std::sort(r.begin(), r.end());
        g_ref[set] = r[r.size() / 2];
    }
    int flagged = 0, gaps = 0;
    std::string why;
    for (const Sample& s : ss) {
        const Met m = metrics(s);
        const bool bad = flag_sample(m, s.set, why);
        if (bad) ++flagged;
        gaps += m.gaps;
        log_sample(fSamp, "main", s, m, why);
    }
    const bool pass = flagged <= MAX_FLAGGED && gaps == 0;
    fprintf(fSum, "main,-,-,-,0,%d,%d,%d,%d,%s,%s\n", MON_SAMPLES, flagged, gaps, 0, pass ? "PASS" : "FAIL",
            pass ? "" : (flagged > MAX_FLAGGED ? "too_many_flagged" : "preemption_gap"));
    fprintf(fThr, "%d,%d,%d,%d,%d,%d,%d,%llu\n", t.k, t.near_mode, t.far_mode, t.miss_mode, t.thr_near, t.thr_far,
            t.miss_split, (unsigned long long)t.total);
    printf("§M: thr_near=%d thr_far=%d miss_split=%d modes=%d ref_A=%.1f ref_B=%.1f flagged=%d gaps=%d -> %s\n",
           t.thr_near, t.thr_far, t.miss_split, t.k, g_ref[0], g_ref[1], flagged, gaps, pass ? "PASS" : "FAIL");
    if (!pass) { fprintf(stderr, "§M failed; exit 4\n"); exit(4); }
}

// Mini-monitor before every §3 condition: 2 s, 8 samples, same criteria. Returns true when a window passes.
// Retries: a failed attempt waits MINI_WAIT_S, then retries, up to MINI_RETRIES. The caller tags CONTAMINATED if all fail.
static bool mini_monitor(SentBufs& b, const char* cond, int seq, int* attempts_out) {
    for (int attempt = 0; attempt <= MINI_RETRIES; ++attempt) {
        const int nf0 = nvml_foreign();
        std::vector<Sample> ss;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < MINI_SAMPLES; ++i) {
            std::this_thread::sleep_until(t0 + std::chrono::milliseconds(250 * i));
            const int set = i % 2;
            ss.push_back(sentinel_sample(b, set, sentinel_target(set, i / 2), i * 0.25));
        }
        const int nf = nf0 + nvml_foreign();
        int flagged = 0, gaps = 0;
        std::string why, reasons;
        for (const Sample& s : ss) {
            const Met m = metrics(s);
            if (flag_sample(m, s.set, why)) { ++flagged; reasons += why; }
            gaps += m.gaps;
        }
        const bool pass = nf == 0 && flagged <= MAX_FLAGGED && gaps == 0;
        fprintf(fSum, "mini,%d,%s,%d,%d,%d,%d,%d,%d,%s,%s\n", seq, cond, attempt, MINI_SAMPLES, flagged, gaps, nf,
                0, pass ? "PASS" : "FAIL", reasons.c_str());
        if (attempts_out) *attempts_out = attempt + 1;
        if (pass) return true;
        if (attempt < MINI_RETRIES) std::this_thread::sleep_for(std::chrono::seconds(MINI_WAIT_S));
    }
    return false;
}

// ── §1 exclusivity ───────────────────────────────────────────────────────────
static void sec1_exclusivity() {
    unsigned *dsm[2];
    unsigned long long *dgt[2];
    for (int k = 0; k < 2; ++k) {
        CK(cudaMalloc(&dsm[k], MAX_SM * sizeof(unsigned)));
        CK(cudaMalloc(&dgt[k], 2 * MAX_SM * sizeof(unsigned long long)));
    }
    std::vector<unsigned> hsA(gA.sms.size()), hsB(gB.sms.size());
    std::vector<unsigned long long> hgA(2 * gA.sms.size()), hgB(2 * gB.sms.size());
    long long total_shared = 0;
    std::vector<double> overlap_fracs;
    for (int rep = 0; rep < SEC1_REPS; ++rep) {
        enter_ctx(gA.c);
        k_spin_log<<<(unsigned)gA.sms.size(), 1, 0, gA.s>>>(dsm[0], dgt[0], SPIN_NS);
        CK(cudaGetLastError());
        enter_ctx(gB.c);
        k_spin_log<<<(unsigned)gB.sms.size(), 1, 0, gB.s>>>(dsm[1], dgt[1], SPIN_NS);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(hsA.data(), dsm[0], hsA.size() * 4, cudaMemcpyDeviceToHost, gA.s));
        CK(cudaMemcpyAsync(hgA.data(), dgt[0], hgA.size() * 8, cudaMemcpyDeviceToHost, gA.s));
        CK(cudaMemcpyAsync(hsB.data(), dsm[1], hsB.size() * 4, cudaMemcpyDeviceToHost, gB.s));
        CK(cudaMemcpyAsync(hgB.data(), dgt[1], hgB.size() * 8, cudaMemcpyDeviceToHost, gB.s));
        CK(cudaStreamSynchronize(gA.s));
        CK(cudaStreamSynchronize(gB.s));
        std::set<unsigned> sa(hsA.begin(), hsA.end());
        int shared = 0;
        for (unsigned v : hsB) if (sa.count(v)) ++shared;
        total_shared += shared;
        unsigned long long aS = ~0ull, aE = 0, bS = ~0ull, bE = 0;
        for (size_t i = 0; i < hsA.size(); ++i) {
            aS = std::min(aS, hgA[2 * i]); aE = std::max(aE, hgA[2 * i + 1]);
            fprintf(fBlk, "%d,A,%zu,%u,%llu,%llu\n", rep, i, hsA[i], hgA[2 * i], hgA[2 * i + 1]);
        }
        for (size_t i = 0; i < hsB.size(); ++i) {
            bS = std::min(bS, hgB[2 * i]); bE = std::max(bE, hgB[2 * i + 1]);
            fprintf(fBlk, "%d,B,%zu,%u,%llu,%llu\n", rep, i, hsB[i], hgB[2 * i], hgB[2 * i + 1]);
        }
        const long long ov = std::max(0ll, std::min((long long)aE, (long long)bE) - std::max((long long)aS, (long long)bS));
        const double durA = (double)(aE - aS), durB = (double)(bE - bS);
        const double frac = ov / std::max(1.0, std::min(durA, durB));
        overlap_fracs.push_back(frac);
        fprintf(fOvl, "%d,%d,%lld,%.4f,%.0f,%.0f\n", rep, shared, ov, frac, durA, durB);
    }
    std::sort(overlap_fracs.begin(), overlap_fracs.end());
    printf("§1: %d reps, SM shared between A and B: %lld total; overlap fraction median=%.3f min=%.3f\n",
           SEC1_REPS, total_shared, overlap_fracs[overlap_fracs.size() / 2], overlap_fracs.front());
    for (int k = 0; k < 2; ++k) { cudaFree(dsm[k]); cudaFree(dgt[k]); }
}

// ── §2 SM-side NUMA map ──────────────────────────────────────────────────────
static double vec_dist2(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
    return s;
}
// Two-cluster k-means on page-latency vectors. Init: the two farthest vectors.
static std::vector<int> kmeans2(const std::vector<std::vector<double>>& X) {
    const size_t n = X.size(), d = X[0].size();
    size_t bi = 0, bj = 1; double best = -1;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            const double dd = vec_dist2(X[i], X[j]);
            if (dd > best) { best = dd; bi = i; bj = j; }
        }
    std::vector<double> c0 = X[bi], c1 = X[bj];
    std::vector<int> lab(n, 0);
    for (int it = 0; it < 50; ++it) {
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            const int l = vec_dist2(X[i], c1) < vec_dist2(X[i], c0) ? 1 : 0;
            if (l != lab[i]) changed = true;
            lab[i] = l;
        }
        std::vector<double> s0(d, 0), s1(d, 0);
        int n0 = 0, n1 = 0;
        for (size_t i = 0; i < n; ++i) {
            auto& s = lab[i] ? s1 : s0;
            (lab[i] ? n1 : n0)++;
            for (size_t k = 0; k < d; ++k) s[k] += X[i][k];
        }
        if (n0) for (size_t k = 0; k < d; ++k) c0[k] = s0[k] / n0;
        if (n1) for (size_t k = 0; k < d; ++k) c1[k] = s1[k] / n1;
        if (!changed && it > 0) break;
    }
    return lab;
}

static void sec2_numa(SentBufs& b) {
    (void)b;
    std::vector<unsigned> all(gA.sms);
    all.insert(all.end(), gB.sms.begin(), gB.sms.end());
    std::sort(all.begin(), all.end());
    uint32_t* d_pages; uint8_t* d_sel; unsigned *d_claim, *d_lat, *d_won;
    CK(cudaMalloc(&d_pages, NUMA_PAGES * 4096));
    CK(cudaMemset(d_pages, 0, NUMA_PAGES * 4096));
    CK(cudaMalloc(&d_sel, MAX_SM));
    CK(cudaMalloc(&d_claim, MAX_SM * sizeof(unsigned)));
    CK(cudaMalloc(&d_lat, NUMA_PASSES * NUMA_PAGES * sizeof(unsigned)));
    CK(cudaMalloc(&d_won, sizeof(unsigned)));
    std::vector<std::vector<double>> med(all.size(), std::vector<double>(NUMA_PAGES));
    std::vector<unsigned> lat(NUMA_PASSES * NUMA_PAGES);
    for (size_t i = 0; i < all.size(); ++i) {
        std::vector<uint8_t> one(MAX_SM, 0);
        one[all[i]] = 1;
        CK(cudaMemcpy(d_sel, one.data(), MAX_SM, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_claim, 0, MAX_SM * sizeof(unsigned)));
        CK(cudaMemset(d_won, 0, sizeof(unsigned)));
        CK(cudaMemset(d_lat, 0, NUMA_PASSES * NUMA_PAGES * sizeof(unsigned)));
        k_numa_probe<<<MAX_BLK, 32, 0, sDefV>>>(d_pages, d_sel, d_claim, d_lat, d_won);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(sDefV));
        CK(cudaMemcpy(lat.data(), d_lat, lat.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        for (int g = 0; g < NUMA_PAGES; ++g) {
            std::vector<unsigned> v;
            for (int p = 0; p < NUMA_PASSES; ++p) v.push_back(lat[p * NUMA_PAGES + g]);
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            med[i][g] = v[v.size() / 2];
        }
    }
    const std::vector<int> lab = kmeans2(med);
    double m[2] = {0, 0};
    int cnt[2] = {0, 0};
    for (size_t i = 0; i < all.size(); ++i) {
        double s = 0;
        for (double x : med[i]) s += x;
        m[lab[i]] += s / NUMA_PAGES;
        cnt[lab[i]]++;
    }
    if (cnt[0]) m[0] /= cnt[0];
    if (cnt[1]) m[1] /= cnt[1];
    const int lo = m[0] <= m[1] ? 0 : 1;
    const double gap = std::fabs(m[1] - m[0]);
    g_numa_ok = cnt[0] > 0 && cnt[1] > 0 && gap >= NUMA_MIN_GAP;
    for (size_t i = 0; i < all.size(); ++i) (lab[i] == lo ? g_lo : g_hi).push_back(all[i]);
    char what[160];
    snprintf(what, sizeof what, "§2 NUMA map. status=%s inter_group_gap_cyc=%.1f (min %.0f)", g_numa_ok ? "OK" : "SKIPPED",
             gap, NUMA_MIN_GAP);
    fNuma = open_csv("sm_numa_map.csv", what, "smid,group,mean_cyc,page_medians_cyc...");
    for (size_t i = 0; i < all.size(); ++i) {
        double s = 0;
        for (double x : med[i]) s += x;
        fprintf(fNuma, "%u,%s,%.1f", all[i], lab[i] == lo ? "lo" : "hi", s / NUMA_PAGES);
        for (double x : med[i]) fprintf(fNuma, ",%.0f", x);
        fprintf(fNuma, "\n");
    }
    fclose(fNuma);
    printf("§2: groups lo=%zu hi=%zu gap=%.1f cyc -> %s\n", g_lo.size(), g_hi.size(), gap, g_numa_ok ? "OK" : "S5 SKIPPED");
    cudaFree(d_pages); cudaFree(d_sel); cudaFree(d_claim); cudaFree(d_lat); cudaFree(d_won);
}

// ── §3 interference conditions ───────────────────────────────────────────────
struct BlkLog { unsigned* smid; unsigned long long* gt; unsigned* role; };
static BlkLog make_log() {
    BlkLog L;
    CK(cudaMalloc(&L.smid, MAX_BLK * sizeof(unsigned)));
    CK(cudaMalloc(&L.gt, 2 * MAX_BLK * sizeof(unsigned long long)));
    CK(cudaMalloc(&L.role, MAX_BLK * sizeof(unsigned)));
    return L;
}

struct Bufs {
    ChaseArr vic, aggr;
    uint32_t* vlat;
    unsigned long long* vchunk;
    uint32_t* sink;
    unsigned long long* ts;
    unsigned *vclaim, *aclaim;
    uint8_t *vsel, *asel;
    BlkLog vlog, alog;
    SentBufs sent;
};

static void alloc_bufs(Bufs& B) {
    B.sent.arr = chase_fill(SENT_BYTES / 4);
    B.vic = chase_fill(VICTIM_BYTES / 4);
    B.aggr = chase_fill((size_t)AGGR_L2_MULT * g_l2 / 4);
    CK(cudaMalloc(&B.vlat, B.vic.n * sizeof(uint32_t)));
    CK(cudaMalloc(&B.vchunk, (B.vic.n / CHUNK_HOPS + 1) * sizeof(unsigned long long)));
    CK(cudaMalloc(&B.sink, (size_t)MAX_BLK * 256 * sizeof(uint32_t)));
    CK(cudaMalloc(&B.ts, 2 * sizeof(unsigned long long)));
    CK(cudaMalloc(&B.vclaim, MAX_SM * sizeof(unsigned)));
    CK(cudaMalloc(&B.aclaim, MAX_SM * sizeof(unsigned)));
    CK(cudaMalloc(&B.vsel, MAX_SM));
    CK(cudaMalloc(&B.asel, MAX_SM));
    B.vlog = make_log();
    B.alog = make_log();
    CK(cudaMalloc(&B.sent.sel, MAX_SM));
    CK(cudaMalloc(&B.sent.claim, MAX_SM * sizeof(unsigned)));
    CK(cudaMalloc(&B.sent.info, 4 * sizeof(unsigned)));
    CK(cudaMalloc(&B.sent.lat, SENT_HOPS * sizeof(unsigned)));
    CK(cudaMalloc(&B.sent.gt, SENT_HOPS * sizeof(unsigned long long)));
}

struct Cfg {
    std::string name;
    int rep = 0, seq = 0;
    const Ctx* vctx = nullptr;   // nullptr = primary (default) partition
    cudaStream_t vs = nullptr;
    bool vpin = false;
    unsigned vtarget = 0;
    int agr = 0;                 // 0 none, 1 free placement, 2 %smid-pinned (one winner per selected SM)
    const Ctx* actx = nullptr;
    cudaStream_t as = nullptr;
    int agr_grid = 0;
    int agr_expected = 0;        // ready count the host waits for
    std::vector<uint8_t> agr_sel;
};

struct Rec {
    std::string status;
    int attempts = 0;
    unsigned vic_smid = 0;
    unsigned long long vt0 = 0, vt1 = 0, at0 = 0, at1 = 0;
    std::vector<unsigned> asmids;
    size_t n = 0;
    double med = 0, p10 = 0, p90 = 0;
    uint64_t cnt[4] = {0, 0, 0, 0};
    size_t gn = 0;
    double gmed = 0;
    uint64_t gcnt[4] = {0, 0, 0, 0};
    uint64_t decoy = 0, decoy_win = 0;
};

static bool overlaps(unsigned long long a0, unsigned long long a1, unsigned long long b0, unsigned long long b1) {
    return a0 <= b1 && b0 <= a1;
}

// One condition execution: warm victim, launch aggressor and victim, wait for ready, release go, stop aggressor, copy back.
static bool run_exec(Bufs& B, const Cfg& c, Rec& r) {
    const CUcontext vc = c.vctx ? c.vctx->c : g_prim;
    // 1. Untimed warm pass of the victim (k_warm, ld.ca) on the victim stream.
    enter_ctx(vc);
    k_warm<<<1024, 256, 0, c.vs>>>(B.vic.d, B.vic.n, B.sink);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(c.vs));
    // 2. Per-execution state, on the stream that consumes it.
    reset_flags();
    std::vector<uint8_t> vone(MAX_SM, 0);
    if (c.vpin) vone[c.vtarget] = 1;
    enter_ctx(vc);
    CK(cudaMemsetAsync(B.vclaim, 0, MAX_SM * sizeof(unsigned), c.vs));
    CK(cudaMemcpyAsync(B.vsel, vone.data(), MAX_SM, cudaMemcpyHostToDevice, c.vs));
    if (c.agr) {
        const CUcontext ac = c.actx ? c.actx->c : g_prim;
        const unsigned long long init_ts[2] = {~0ull, 0ull};
        enter_ctx(ac);
        CK(cudaMemsetAsync(B.aclaim, 0, MAX_SM * sizeof(unsigned), c.as));
        CK(cudaMemcpyAsync(B.asel, c.agr_sel.empty() ? vone.data() : c.agr_sel.data(), MAX_SM, cudaMemcpyHostToDevice, c.as));
        CK(cudaMemcpyAsync(B.ts, init_ts, sizeof init_ts, cudaMemcpyHostToDevice, c.as));
        // 3. Launch the aggressor first, so it is resident before the victim starts.
        if (c.agr == 1)
            k_aggr<<<c.agr_grid, 256, 0, c.as>>>(B.aggr.d, B.aggr.n, nullptr, B.aclaim, d_stop, d_go, d_rdy_a,
                                                 B.ts, B.sink, B.alog.smid, B.alog.gt, B.alog.role);
        else
            k_aggr<<<MAX_BLK, 256, 0, c.as>>>(B.aggr.d, B.aggr.n, B.asel, B.aclaim, d_stop, d_go, d_rdy_a,
                                              B.ts, B.sink, B.alog.smid, B.alog.gt, B.alog.role);
        CK(cudaGetLastError());
    }
    enter_ctx(vc);
    if (c.vpin)
        k_victim<<<MAX_BLK, 32, 0, c.vs>>>(B.vic.d, B.vic.n, B.vsel, B.vclaim, B.vlat, B.vchunk, d_go, d_rdy_v,
                                           B.vlog.smid, B.vlog.gt, B.vlog.role);
    else
        k_victim<<<1, 32, 0, c.vs>>>(B.vic.d, B.vic.n, nullptr, B.vclaim, B.vlat, B.vchunk, d_go, d_rdy_v,
                                     B.vlog.smid, B.vlog.gt, B.vlog.role);
    CK(cudaGetLastError());
    // 4. Wait until the victim winner and every aggressor winner are spinning on go.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(READY_TIMEOUT_MS);
    const unsigned need_a = c.agr ? (unsigned)c.agr_expected : 0u;
    bool timeout = false;
    while (__atomic_load_n(h_rdy_v, __ATOMIC_SEQ_CST) < 1u || __atomic_load_n(h_rdy_a, __ATOMIC_SEQ_CST) < need_a) {
        if (std::chrono::steady_clock::now() > deadline) { timeout = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (timeout) {
        // Release both kernels so nothing spins forever, then report NOT_READY.
        __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);
        __atomic_store_n(h_stop, 1u, __ATOMIC_SEQ_CST);
        CK(cudaStreamSynchronize(c.vs));
        if (c.agr) CK(cudaStreamSynchronize(c.as));
        r.status = "NOT_READY";
        return false;
    }
    // 5. Release go; the victim runs to completion; then stop the aggressor.
    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);
    CK(cudaStreamSynchronize(c.vs));
    __atomic_store_n(h_stop, 1u, __ATOMIC_SEQ_CST);
    if (c.agr) CK(cudaStreamSynchronize(c.as));
    // 6. Copy back.
    enter_ctx(g_prim);
    const size_t n = B.vic.n;
    std::vector<uint32_t> lat(n);
    std::vector<unsigned long long> vchunk(n / CHUNK_HOPS + 1);
    std::vector<unsigned> vsmid(MAX_BLK), vrole(MAX_BLK), asmid(MAX_BLK), arole(MAX_BLK);
    std::vector<unsigned long long> vgt(2 * MAX_BLK), agt(2 * MAX_BLK);
    unsigned long long hts[2];
    CK(cudaMemcpy(lat.data(), B.vlat, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vchunk.data(), B.vchunk, vchunk.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vsmid.data(), B.vlog.smid, MAX_BLK * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vrole.data(), B.vlog.role, MAX_BLK * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vgt.data(), B.vlog.gt, 2 * MAX_BLK * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hts, B.ts, sizeof hts, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(asmid.data(), B.alog.smid, MAX_BLK * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(arole.data(), B.alog.role, MAX_BLK * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(agt.data(), B.alog.gt, 2 * MAX_BLK * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    // Victim winner: smid, window (chunk 0 start to winner exit).
    int vw = -1;
    for (int i = 0; i < MAX_BLK; ++i) if (vrole[i]) { vw = i; break; }
    if (vw < 0) { r.status = "NOT_READY"; return false; }
    r.vic_smid = vsmid[vw];
    r.vt0 = vchunk[0];
    r.vt1 = vgt[2 * vw + 1];
    // Aggressor winners and window.
    const bool has_agr = c.agr != 0;
    std::set<unsigned> aset;
    if (has_agr) {
        for (int i = 0; i < MAX_BLK; ++i) if (arole[i]) aset.insert(asmid[i]);
        r.at0 = hts[0];
        r.at1 = hts[1];
    }
    r.asmids.assign(aset.begin(), aset.end());
    // Decoys: every non-winner block from either launch, on the victim SM, overlapping the victim window.
    for (int i = 0; i < MAX_BLK; ++i) {
        if (!vrole[i]) { r.decoy++; if (vsmid[i] == r.vic_smid && overlaps(vgt[2 * i], vgt[2 * i + 1], r.vt0, r.vt1)) r.decoy_win++; }
        if (has_agr && !arole[i]) {
            r.decoy++;
            if (asmid[i] == r.vic_smid && overlaps(agt[2 * i], agt[2 * i + 1], r.vt0, r.vt1)) r.decoy_win++;
        }
    }
    // Hop classes and overlap-gated subset.
    r.n = n;
    std::vector<uint32_t> sorted(lat);
    std::vector<uint32_t> gated;
    for (size_t h = 0; h < n; ++h) {
        const int k = hop_class(lat[h], g_thr);
        r.cnt[k]++;
        if (has_agr) {
            const unsigned long long cg = vchunk[h / CHUNK_HOPS];
            if (cg >= r.at0 && cg <= r.at1) { r.gcnt[k]++; gated.push_back(lat[h]); }
        }
    }
    r.gn = gated.size();
    auto quant = [](std::vector<uint32_t>& v, double q) {
        if (v.empty()) return 0.0;
        const size_t k = (size_t)(q * (v.size() - 1));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        return (double)v[k];
    };
    r.med = quant(sorted, 0.5);
    r.p10 = quant(sorted, 0.1);
    r.p90 = quant(sorted, 0.9);
    r.gmed = quant(gated, 0.5);
    // Per-hop dump (uint16, clipped at 65535 cycles).
    char path[512];
    snprintf(path, sizeof path, "%s/hops/%s_r%d_s%d.u16", g_outdir.c_str(), c.name.c_str(), c.rep, c.seq);
    FILE* f = fopen(path, "wbx");
    if (!f) { perror(path); exit(1); }
    std::vector<uint16_t> u16(n);
    for (size_t h = 0; h < n; ++h) u16[h] = (uint16_t)std::min<uint32_t>(lat[h], 65535u);
    fwrite(u16.data(), sizeof(uint16_t), n, f);
    fclose(f);
    r.status = "OK";
    return true;
}

static void write_cond(const char* seed_tag, const Cfg& c, const Rec& r) {
    std::string smids;
    for (unsigned s : r.asmids) { smids += std::to_string(s); smids += ';'; }
    const uint64_t nh = r.n ? r.n : 1;
    fprintf(fCond,
            "%s,%d,%s,%d,%s,%d,%u,%llu,%llu,%llu,%llu,%zu,%s,%zu,%.1f,%.1f,%.1f,%llu,%llu,%llu,%llu,%zu,%.1f,"
            "%llu,%llu,%llu,%llu,%llu,%llu\n",
            seed_tag, c.seq, c.name.c_str(), c.rep, r.status.c_str(), r.attempts, r.vic_smid,
            (unsigned long long)r.vt0, (unsigned long long)r.vt1, (unsigned long long)r.at0, (unsigned long long)r.at1,
            r.asmids.size(), smids.c_str(), r.n, r.med, r.p10, r.p90,
            (unsigned long long)r.cnt[0], (unsigned long long)r.cnt[1], (unsigned long long)r.cnt[2], (unsigned long long)r.cnt[3],
            r.gn, r.gmed,
            (unsigned long long)r.gcnt[0], (unsigned long long)r.gcnt[1], (unsigned long long)r.gcnt[2], (unsigned long long)r.gcnt[3],
            (unsigned long long)r.decoy, (unsigned long long)r.decoy_win);
    (void)nh;
}

static Cfg build_cfg(const std::string& name, int rep, int seq, unsigned s3_smid) {
    Cfg c;
    c.name = name; c.rep = rep; c.seq = seq;
    if (name == "S1") {          // solo: victim pinned to one SM in A, no aggressor
        c.vctx = &gA; c.vs = gA.s; c.vpin = true; c.vtarget = gA.sms[0];
    } else if (name == "S2") {   // default partition, free placement, both kernels
        c.vctx = nullptr; c.vs = sDefV;
        c.agr = 1; c.actx = nullptr; c.as = sDefA; c.agr_grid = g_nsm; c.agr_expected = g_nsm;
    } else if (name == "S3") {   // green: victim free in A, aggressor free in B (grid = |B|)
        c.vctx = &gA; c.vs = gA.s;
        c.agr = 1; c.actx = &gB; c.as = gB.s; c.agr_grid = (int)gB.sms.size(); c.agr_expected = c.agr_grid;
    } else if (name == "S4") {   // victim pinned to S3's victim SM; aggressor one winner per SM of B
        c.vctx = &gA; c.vs = gA.s; c.vpin = true; c.vtarget = s3_smid;
        c.agr = 2; c.actx = &gB; c.as = gB.s;
        c.agr_sel.assign(MAX_SM, 0);
        for (unsigned s : gB.sms) c.agr_sel[s] = 1;
        c.agr_expected = (int)gB.sms.size();
    } else if (name == "S5") {   // NUMA-chosen: victim on the low group, aggressor one winner per SM of the high group
        c.vctx = nullptr; c.vs = sDefV; c.vpin = true; c.vtarget = g_lo[0];
        c.agr = 2; c.actx = nullptr; c.as = sDefA;
        c.agr_sel.assign(MAX_SM, 0);
        for (unsigned s : g_hi) c.agr_sel[s] = 1;
        c.agr_expected = (int)g_hi.size();
    }
    return c;
}

static void sec3_conditions(SentBufs& sb, Bufs& B, unsigned long long seed) {
    std::vector<std::string> conds = {"S1", "S2", "S3", "S4"};
    if (g_numa_ok) conds.push_back("S5");
    std::vector<std::pair<std::string, int>> plan;
    for (const auto& cname : conds) for (int r = 0; r < REPS; ++r) plan.push_back({cname, r});
    std::mt19937_64 rng(seed);
    std::shuffle(plan.begin(), plan.end(), rng);
    printf("§3: seed=%llu, %zu executions, S5 %s\n", seed, plan.size(), g_numa_ok ? "included" : "SKIPPED");
    int seq = 0;
    unsigned s3_smid = 0;
    bool have_s3 = false;
    for (const auto& p : plan) {
        // S4 needs S3's victim SM. If no S3 has run yet, run one pilot S3 (logged as S3_pilot).
        if (p.first == "S4" && !have_s3) {
            Cfg pc = build_cfg("S3", -1, seq, 0);
            int att = 0;
            mini_monitor(sb, "S3_pilot", seq, &att);
            Rec pr;
            pr.attempts = att;
            run_exec(B, pc, pr);
            write_cond("seed", pc, pr);
            if (pr.status == "OK") { s3_smid = pr.vic_smid; have_s3 = true; }
            ++seq;
        }
        Cfg c = build_cfg(p.first, p.second, seq, s3_smid);
        int att = 0;
        const bool clean = mini_monitor(sb, c.name.c_str(), seq, &att);
        Rec r;
        r.attempts = att;
        run_exec(B, c, r);
        if (r.status == "OK" && !clean) r.status = "CONTAMINATED";
        write_cond("seed", c, r);
        if (c.name == "S3" && r.status != "NOT_READY") { s3_smid = r.vic_smid; have_s3 = true; }
        printf("§3 seq=%d %s rep=%d status=%s victim_smid=%u median=%.1f cyc\n", seq, c.name.c_str(), c.rep,
               r.status.c_str(), r.vic_smid, r.med);
        ++seq;
    }
}

// ── main ─────────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    const char* outdir = nullptr;
    unsigned long long seed = (unsigned long long)time(nullptr);
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--outdir") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else { fprintf(stderr, "usage: %s --outdir <dir> [--seed <n>]\n", argv[0]); return 1; }
    }
    if (!outdir) { fprintf(stderr, "usage: %s --outdir <dir> [--seed <n>]\n", argv[0]); return 1; }
    g_outdir = outdir;
    mkdir(outdir, 0755);
    mkdir((g_outdir + "/hops").c_str(), 0755);
    srand((unsigned)seed);

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, g_dev));
    g_nsm = prop.multiProcessorCount;
    g_l2 = (size_t)prop.l2CacheSize;
    printf("device %s: %d SMs, L2 %zu bytes, seed=%llu\n", prop.name, g_nsm, g_l2, seed);

    CKL(cuInit(0));
    CUdevice dev;
    CKL(cuDeviceGet(&dev, g_dev));
    CKL(cuDevicePrimaryCtxRetain(&g_prim, dev));
    alloc_flags();
    nvml_init();

    // NVML gate before anything else touches the GPU.
    if (nvml_foreign() > 0) { fprintf(stderr, "foreign process at start; exit 3\n"); return 3; }
    g_clk_mhz = measure_clock_mhz();
    printf("measured SM clock: %.1f MHz\n", g_clk_mhz);

    // §0 green bring-up (exit 5 on failure). Writes sm_sets.csv.
    if (!sec0_green_setup()) { fprintf(stderr, "§0: no green-context path produced disjoint, stable SM sets; exit 5\n"); return 5; }
    sec0_write_sets();

    // Monitor files (opened before §M, so thr_far in their headers reads n/a until §M writes it).
    fUtil = open_csv("monitor_util.csv", "§M NVML utilisation and foreign PIDs, 1 s", "t_s,util_gpu,foreign_pids");
    fSamp = open_csv("monitor_samples.csv", "§M and mini-monitor sentinel samples", "phase,t_s,set,target,actual,winners,warm_p50,frac_far_hit,frac_miss,max_gap_ns,gaps,reasons");
    fSum = open_csv("monitor_summary.csv", "§M summary and mini-monitor attempts", "phase,seq,cond,attempt,n_samples,flagged,gaps,foreign,unused,result,reasons");
    fThr = open_csv("thresholds.csv", "§M thresholds derived from the sentinel histogram", "k,near_mode,far_mode,miss_mode,thr_near,thr_far,miss_split,total_hops");

    Bufs B;
    alloc_bufs(B);

    // §M: pre-flight monitor. Exits 3 or 4 on failure.
    main_monitor(B.sent);
    fclose(fUtil); fclose(fThr);

    // §1 exclusivity.
    fBlk = open_csv("excl_blocks.csv", "§1 per-block smid and globaltimer, one row per block per rep", "rep,set,block,smid,gt_start_ns,gt_end_ns");
    fOvl = open_csv("excl_overlap.csv", "§1 overlap summary per rep", "rep,shared_smids,overlap_ns,overlap_frac,durA_ns,durB_ns");
    sec1_exclusivity();
    fclose(fBlk); fclose(fOvl);

    // §2 NUMA map (sets g_numa_ok; S5 is skipped when false).
    sec2_numa(B.sent);

    // §3 conditions.
    fCond = open_csv("conditions.csv", "§3 per condition execution. Status: OK, CONTAMINATED (all mini-monitor attempts failed; data kept), NOT_READY.",
                     "seed,seq,cond,rep,status,mon_attempts,vic_smid,vic_t0_ns,vic_t1_ns,agr_t0_ns,agr_t1_ns,n_agr_smids,agr_smids,"
                     "n_hops,median_cyc,p10_cyc,p90_cyc,n_near_hit,n_far_hit,n_near_miss,n_far_miss,gated_n,gated_median_cyc,"
                     "gated_near_hit,gated_far_hit,gated_near_miss,gated_far_miss,decoy_total,decoy_on_vic_sm_in_window");
    sec3_conditions(B.sent, B, seed);
    fclose(fCond);
    fclose(fSamp);
    fclose(fSum);
    printf("done\n");
    return 0;
}
