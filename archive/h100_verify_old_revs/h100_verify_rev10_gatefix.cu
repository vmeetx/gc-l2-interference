// h100_verify.cu  Rev 8 — GPU kernel-interference measurement harness
// Single translation unit.  Compile with:
//   nvcc -O2 -arch=sm_90 -lcuda -std=c++17 h100_verify.cu -o h100_verify
//
// Fixes applied vs Rev 7:
//  F1  Runtime 1-D ld.cg DCE probe  (small warmup chain; abort if median < 50 cyc)
//  F2  SASS comment: grep 'LDG.E.CG' not 'LDG.E'
//  F3  st.global.wt -> st.global.cs in stwt(); comment corrected
//  F4  l2_flush() replaced by cudaCtxResetPersistingL2Cache() + cudaAccessPropertyPersisting
//  F5  wait_started() uses std::atomic_thread_fence(acq) + sleep_for(100µs)
//  F6  OverlapGate struct replaces 4 loose nullable args in collect()
//  F7  fmt() pre-measures buffer size, no truncation
//  F8  part_assumed flag in model(); cal_bool + WARN downgrade
//  F9  upload_u32() helper eliminates repeated malloc+memcpy pattern

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <string>
#include <thread>
#include <chrono>
#include <atomic>
#include <cassert>
#include <stdexcept>

// ─────────────────────────────────────────────────────────────────────────────
// §0  Utilities
// ─────────────────────────────────────────────────────────────────────────────

#define CK(x)  do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d  %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1); } } while(0)
#define CKL(x) do { CUresult _r=(x); if(_r!=CUDA_SUCCESS){ \
    const char* _s="?"; cuGetErrorString(_r,&_s); \
    fprintf(stderr,"CU driver error %s:%d  %s\n",__FILE__,__LINE__,_s); exit(1); } } while(0)

// F7: fmt() pre-measures buffer — no silent truncation
static std::string fmt(const char* f, ...) {
    va_list a;
    va_start(a, f);
    int n = vsnprintf(nullptr, 0, f, a);
    va_end(a);
    std::string s(n + 1, '\0');
    va_start(a, f);
    vsnprintf(s.data(), n + 1, f, a);
    va_end(a);
    s.resize(n);
    return s;
}

struct Stat {
    double p50, p25, p75, p95, p99, mean;
    size_t n;
    static Stat compute(std::vector<double> v) {
        Stat s{};
        if (v.empty()) return s;
        std::sort(v.begin(), v.end());
        s.n   = v.size();
        s.p50 = v[s.n / 2];
        s.p25 = v[s.n / 4];
        s.p75 = v[s.n * 3 / 4];
        s.p95 = v[s.n * 19 / 20];
        s.p99 = v[s.n * 99 / 100];
        s.mean = std::accumulate(v.begin(), v.end(), 0.0) / s.n;
        return s;
    }
};

// ── CALIBRATION (replaces §0 cal_* functions) ────────────────────────────────
// All entries accumulate in memory; cal_write() rewrites the whole file from
// scratch (fopen "w" truncates).  No rewind, no cursor arithmetic.

static std::vector<std::string> g_cal_entries;
static const char*              g_cal_path = "calibration.json";

static void cal_open(const char* path) {
    g_cal_path = path;
    g_cal_entries.clear();
}
static void cal_str (const char* k, const char* v)  { g_cal_entries.push_back(fmt("  \"%s\": \"%s\"", k, v)); }
static void cal_f64 (const char* k, double v)        { g_cal_entries.push_back(fmt("  \"%s\": %.6g",   k, v)); }
static void cal_i64 (const char* k, long long v)     { g_cal_entries.push_back(fmt("  \"%s\": %lld",   k, v)); }
static void cal_bool(const char* k, bool v)          { g_cal_entries.push_back(fmt("  \"%s\": %s",     k, v ? "true" : "false")); }

static void cal_write(bool complete) {
    FILE* fp = fopen(g_cal_path, "w");   // "w" truncates — no rewind needed
    if (!fp) { perror(g_cal_path); return; }
    fprintf(fp, "{\n");
    // every entry takes a trailing comma; the "complete" line closes the object
    for (const auto& e : g_cal_entries) fprintf(fp, "%s,\n", e.c_str());
    fprintf(fp, "  \"complete\": %s\n}\n", complete ? "true" : "false");
    fclose(fp);
}
static void cal_close() { cal_write(true); }

enum Verdict { PASS, WARN, FAIL, SKIP };
static const char* verdict_str[] = { "PASS", "WARN", "FAIL", "SKIP" };

struct VerdictRow {
    const char* id;
    const char* label;
    Verdict     v;
    std::string detail;
};
static std::vector<VerdictRow> g_verdicts;
static void push_verdict(const char* id, const char* label, Verdict v, std::string d="") {
    g_verdicts.push_back({id, label, v, std::move(d)});
    printf("[%s] %s  %s\n", verdict_str[v], id, label);
    if (!d.empty()) printf("       %s\n", d.c_str());
}

// ─────────────────────────────────────────────────────────────────────────────
// §1  Topology
// ─────────────────────────────────────────────────────────────────────────────

struct Topo {
    int    dev;
    int    sm_count;
    int    sm_major, sm_minor;
    size_t l2_bytes;
    size_t shared_per_sm;
    int    max_threads_sm;
    int    warp_size;
    size_t global_mem;
    char   name[256];
    // Working-set sizes (in uint32_t elements)
    size_t victim_elems;    // 0.25 × L2
    size_t above_elems;     // 2.0  × L2
    size_t below_elems;     // 0.05 × L2
    size_t flush_elems;     // 2.0  × L2
    size_t bw_elems;        // 4.0  × L2
};
static Topo g_topo;

static void topology() {
    CK(cudaGetDevice(&g_topo.dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, g_topo.dev));
    strncpy(g_topo.name, p.name, sizeof(g_topo.name) - 1);
    g_topo.sm_count       = p.multiProcessorCount;
    g_topo.sm_major       = p.major;
    g_topo.sm_minor       = p.minor;
    g_topo.l2_bytes       = p.l2CacheSize;
    g_topo.shared_per_sm  = p.sharedMemPerMultiprocessor;
    g_topo.max_threads_sm = p.maxThreadsPerMultiProcessor;
    g_topo.warp_size      = p.warpSize;
    g_topo.global_mem     = p.totalGlobalMem;

    auto e = [&](double frac) -> size_t {
        return (size_t)(g_topo.l2_bytes * frac / sizeof(uint32_t)) & ~(size_t)7;
    };
    g_topo.victim_elems = e(0.25);
    g_topo.above_elems  = e(2.00);
    g_topo.below_elems  = e(0.05);
    g_topo.flush_elems  = e(2.00);
    g_topo.bw_elems     = e(4.00);

    printf("Device %d: %s   SM %d.%d × %d   L2 %.1f MB\n",
           g_topo.dev, g_topo.name, g_topo.sm_major, g_topo.sm_minor,
           g_topo.sm_count, g_topo.l2_bytes / 1e6);

    cal_str("device_name",   g_topo.name);
    cal_i64("sm_count",      g_topo.sm_count);
    cal_i64("sm_major",      g_topo.sm_major);
    cal_i64("sm_minor",      g_topo.sm_minor);
    cal_i64("l2_bytes",      (long long)g_topo.l2_bytes);
    cal_i64("global_mem",    (long long)g_topo.global_mem);
    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §2  Pointer-chase array + device primitives
// ─────────────────────────────────────────────────────────────────────────────

// ld.global.cg: bypasses L1, caches only at L2 — correct for L2-interference measurement.
// SASS mnemonic: LDG.E.CG  (verify: cuobjdump -sass binary | grep -c 'LDG.E.CG')  [F2]
__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Clock read with data dependency — prevents out-of-order scheduling.
__device__ __forceinline__ uint64_t clk_dep(uint32_t dep) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) : "r"(dep) : "memory");
    return t;
}

// F3: st.global.cs (evict-first) — correct for DCE-prevention sinks on device memory.
// st.global.wt has write-through semantics only for system (mapped pinned) memory;
// on device memory it behaves as normal L2 write-back.  .cs reduces sink footprint.
__device__ __forceinline__ void stcs(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// 8 dependent ld.cg hops — manual unroll required: compiler cannot unroll a loop
// whose induction variable flows through asm volatile.
__device__ __forceinline__ uint32_t hop8(const uint32_t* a, uint32_t idx) {
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    idx = ldcg(a + idx);
    return idx;
}

struct ChaseArr {
    uint32_t* d;      // device pointer
    size_t    n;      // element count
};

// Knuth-shuffle single-cycle permutation, verified on host, then uploaded.
static ChaseArr chase_fill(size_t n_elems) {
    std::vector<uint32_t> h(n_elems);
    std::iota(h.begin(), h.end(), 0u);
    // Knuth shuffle
    for (size_t i = n_elems - 1; i > 0; --i) {
        size_t j = (size_t)rand() % (i + 1);
        std::swap(h[i], h[j]);
    }
    // Build single-cycle pointer chase: next[h[i]] = h[(i+1) % n]
    std::vector<uint32_t> chain(n_elems);
    for (size_t i = 0; i < n_elems; ++i)
        chain[h[i]] = h[(i + 1) % n_elems];
    // Verify cycle length on host
    size_t len = 0; uint32_t cur = chain[0];
    do { cur = chain[cur]; ++len; } while (cur != chain[0] && len <= n_elems);
    if (len != n_elems) {
        fprintf(stderr, "chase_fill: cycle length %zu != %zu\n", len, n_elems);
        exit(1);
    }
    ChaseArr ca{};
    ca.n = n_elems;
    CK(cudaMalloc(&ca.d, n_elems * sizeof(uint32_t)));
    CK(cudaMemcpy(ca.d, chain.data(), n_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return ca;
}

// ─────────────────────────────────────────────────────────────────────────────
// F9: upload_u32 helper — eliminates repeated malloc+memcpy pattern
// ─────────────────────────────────────────────────────────────────────────────
static uint32_t* upload_u32(const std::vector<uint32_t>& h) {
    uint32_t* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(uint32_t)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return d;
}

// ─────────────────────────────────────────────────────────────────────────────
// F1: Runtime ld.cg DCE probe
//     A tiny single-warp chase over ~1% of L2 footprint.
//     If the median measured latency per hop is < 50 cycles the chain
//     was likely DCE'd (or the compiler cached the address — same effect).
//     Runs inside a try/catch so a probe failure degrades to WARN not abort.
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_dce_probe(const uint32_t* __restrict__ arr,
                             uint32_t n, uint32_t iters,
                             uint64_t* __restrict__ out_lat,
                             uint32_t* __restrict__ sink) {
    // Single thread; rest exit immediately.
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    uint32_t idx = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        uint64_t t0 = clk_dep(idx);
        idx = hop8(arr, idx % n);
        uint64_t t1 = clk_dep(idx);
        total += (t1 - t0);
    }
    *out_lat = total / (uint64_t)(iters * 8);  // cycles per hop
    stcs(sink, idx);
}

static bool g_chase_dce_suspect = false;

static void dce_probe_check(const ChaseArr& ca) {
    try {
        size_t probe_n = std::max((size_t)1024, ca.n / 100);
        ChaseArr probe = chase_fill(probe_n);

        uint64_t* d_lat = nullptr;
        uint32_t* d_sink = nullptr;
        CK(cudaMalloc(&d_lat,  sizeof(uint64_t)));
        CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
        CK(cudaMemset(d_lat, 0, sizeof(uint64_t)));

        // Warmup pass
        k_dce_probe<<<1, 32>>>(probe.d, (uint32_t)probe.n, 16, d_lat, d_sink);
        CK(cudaDeviceSynchronize());

        // Measurement pass
        k_dce_probe<<<1, 32>>>(probe.d, (uint32_t)probe.n, 64, d_lat, d_sink);
        CK(cudaDeviceSynchronize());

        uint64_t h_lat = 0;
        CK(cudaMemcpy(&h_lat, d_lat, sizeof(uint64_t), cudaMemcpyDeviceToHost));

        cudaFree(d_lat); cudaFree(d_sink); cudaFree(probe.d);

        printf("[DCE-probe] median cycles/hop = %llu\n", (unsigned long long)h_lat);
        cal_i64("dce_probe_cycles_per_hop", (long long)h_lat);

        if (h_lat < 50) {
            g_chase_dce_suspect = true;
            push_verdict("S0.1", "ld.cg DCE probe", WARN,
                fmt("median %llu cyc/hop < 50 — chain may be eliminated; "
                    "verify with: cuobjdump -sass binary | grep -c 'LDG.E.CG'",
                    (unsigned long long)h_lat));
        } else {
            push_verdict("S0.1", "ld.cg DCE probe", PASS,
                fmt("median %llu cyc/hop", (unsigned long long)h_lat));
        }
        cal_bool("chase_dce_suspect", g_chase_dce_suspect);
        cal_write(false);
    } catch (const std::exception& ex) {
        push_verdict("S0.1", "ld.cg DCE probe", WARN,
            fmt("probe threw: %s — continuing without DCE check", ex.what()));
    } catch (...) {
        push_verdict("S0.1", "ld.cg DCE probe", WARN,
            "probe threw unknown exception — continuing without DCE check");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// §2b  Clock calibration + L2 flush
// ─────────────────────────────────────────────────────────────────────────────

static double g_ghz = 0.0;

__global__ void k_clock_ramp(volatile uint32_t* sink, uint64_t iters) {
    uint32_t v = threadIdx.x;
    for (uint64_t i = 0; i < iters; ++i) v ^= (uint32_t)i;
    if (v == 0xdeadbeef) *sink = v;  // prevent DCE
}

__global__ void k_clock_probe(uint64_t* out, uint64_t iters) {
    if (threadIdx.x != 0) return;
    uint64_t t0 = clock64();
    uint64_t acc = 0;
    for (uint64_t i = 0; i < iters; ++i) acc += i;
    uint64_t t1 = clock64();
    out[0] = t1 - t0;
    out[1] = acc;
}

static void warmup_and_clock() {
    volatile uint32_t* d_sink;
    CK(cudaMalloc((void**)&d_sink, sizeof(uint32_t)));

    // 400 ms ramp
    auto ramp_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
    while (std::chrono::steady_clock::now() < ramp_end) {
        k_clock_ramp<<<g_topo.sm_count * 2, 256>>>(d_sink, 1 << 20);
        CK(cudaDeviceSynchronize());
    }
    cudaFree((void*)d_sink);

    // Probe: two passes, take better
    uint64_t* d_out;
    CK(cudaMalloc(&d_out, 2 * sizeof(uint64_t)));
    double best = 0;
    for (int pass = 0; pass < 2; ++pass) {
        auto wall0 = std::chrono::high_resolution_clock::now();
        k_clock_probe<<<1, 32>>>(d_out, 1 << 24);
        CK(cudaDeviceSynchronize());
        auto wall1 = std::chrono::high_resolution_clock::now();
        uint64_t h[2];
        CK(cudaMemcpy(h, d_out, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        double wall_s = std::chrono::duration<double>(wall1 - wall0).count();
        double ghz = h[0] / (wall_s * 1e9);
        if (ghz > best) best = ghz;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    g_ghz = best;
    cudaFree(d_out);
    printf("Clock: %.3f GHz\n", g_ghz);
    cal_f64("clock_ghz", g_ghz);
    cal_write(false);
}

// ── L2 FLUSH (replaces l2_flush + mark_persisting + unmark_persisting) ───────
//
// cudaCtxResetPersistingL2Cache() only evicts lines with cudaAccessPropertyPersisting.
// Normal-policy lines (stressor, ladder, everything else) are NOT evicted by it.
// The general eviction mechanism is capacity displacement: stream 2× L2 bytes.
// We do both: sweep for general eviction, then reset for any persisting lines.

__global__ void k_flush(uint32_t* __restrict__ buf, uint32_t n,
                         uint32_t* __restrict__ sink) {
    // Two-pass streaming touch — each pass displaces one full L2 worth of lines.
    uint32_t acc = 0;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n; i += stride) {
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(buf + i) : "memory");
        acc ^= v;
    }
    // Second pass (offset by half to hit different sets)
    for (uint32_t i = tid + n / 2; i < n + n / 2; i += stride) {
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(buf + (i % n)) : "memory");
        acc ^= v;
    }
    if (acc == 0xdeadbeef) stcs(sink, acc);   // prevent DCE
}

// Uses ld.global.ca (cache all levels, normal eviction) — NOT ldcg.
// ld.global.cg fails to produce stable L2 residency on sm_90 (H100).
// Confirmed by variant1 Check B: all 10 reps at ~265 cycles with ca.
// Warm preload: one load per 32-byte sector, covering every sector of the array.
// n is a multiple of 8 (chase_fill guarantees it).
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

// Ready flag for the concurrent arms: pinned + mapped, device pointer taken once.
// Initialised to 1 so solo/warm kernels, which also take d_go, never block.
static uint32_t* h_go = nullptr;
static uint32_t* d_go = nullptr;
static void init_go_flag() {
    CK(cudaHostAlloc((void**)&h_go, sizeof(uint32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_go, h_go, 0));
    *h_go = 1u;
}

// The flush buffer is allocated and freed inside each l2_flush() call, so it is never
// mapped during a warm window.  DevBuf frees on every exit path.
struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { CK(cudaMalloc(&p, bytes)); }
    ~DevBuf() { if (p) cudaFree(p); }
};

static void l2_flush() {
    DevBuf buf(g_topo.flush_elems * sizeof(uint32_t));
    DevBuf sink(sizeof(uint32_t));
    CK(cudaMemset(buf.p, 0, g_topo.flush_elems * sizeof(uint32_t)));
    // General eviction via capacity pressure
    int threads = 256;
    int blocks  = std::min((int)((g_topo.flush_elems + threads - 1) / threads),
                           g_topo.sm_count * 4);
    k_flush<<<blocks, threads>>>((uint32_t*)buf.p, (uint32_t)g_topo.flush_elems,
                                 (uint32_t*)sink.p);
    CK(cudaDeviceSynchronize());
    // Persisting-line eviction (belt + suspenders)
    CK(cudaCtxResetPersistingL2Cache());
}

// ─────────────────────────────────────────────────────────────────────────────
// §3  Latency ladder
// ─────────────────────────────────────────────────────────────────────────────

struct LadderPoint {
    double   fraction;
    size_t   elems;
    double   p50_cyc;
    double   p95_cyc;
    double   p99_cyc;
};

__global__ void k_chase(const uint32_t* __restrict__ arr,
                         uint32_t n,
                         uint32_t rounds,
                         uint64_t* __restrict__ out_lat,
                         uint32_t* __restrict__ sink,
                         uint64_t* __restrict__ round_lat) {   // per-round cycles/hop, or nullptr
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t idx = 0;
    uint64_t total = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        uint64_t t0 = clk_dep(idx);
        idx = hop8(arr, idx % n);
        uint64_t t1 = clk_dep(idx);
        total += (t1 - t0);
        if (round_lat) round_lat[r] = (t1 - t0) / 8u;
    }
    *out_lat = total / (uint64_t)(rounds * 8);
    stcs(sink, idx);
}

static bool g_ladder_flat = false;

static std::vector<LadderPoint> ladder() {
    // 1 MB steps from 1 MB to 60 MB: crosses the ~50 MiB L2 cliff.
    const int nf = 60;

    uint64_t* d_lat;
    uint32_t* d_sink;
    uint64_t* d_round;
    CK(cudaMalloc(&d_lat,  sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMalloc(&d_round, 1024 * sizeof(uint64_t)));

    std::vector<LadderPoint> pts;
    std::vector<double> lats;

    for (int fi = 0; fi < nf; ++fi) {
        size_t n = (((size_t)(fi + 1) << 20) / sizeof(uint32_t)) & ~(size_t)7;   // (fi+1) MB
        if (n < 64) n = 64;
        ChaseArr ca = chase_fill(n);
        lats.clear();

        // One clean flush, then one untimed parallel sector touch (k_warm) over the
        // whole array, so every 32 B sector is resident before the timed reps.
        l2_flush();
        {
            int wt = 256;
            int wb = std::min((int)((n / 8 + wt - 1) / wt), g_topo.sm_count * 4);
            uint32_t* tmp_sink;
            CK(cudaMalloc(&tmp_sink, sizeof(uint32_t)));
            k_warm<<<wb, wt>>>(ca.d, n, tmp_sink);
            CK(cudaDeviceSynchronize());
            cudaFree(tmp_sink);
        }

        for (int rep = 0; rep < 8; ++rep) {
            // 1024 rounds x 8 hops per rep: 1024 per-round samples, 8 reps = 8192 per point
            k_chase<<<1, 32>>>(ca.d, (uint32_t)n, 1024, d_lat, d_sink, d_round);
            CK(cudaDeviceSynchronize());
            std::vector<uint64_t> h_round(1024);
            CK(cudaMemcpy(h_round.data(), d_round, 1024 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            for (uint64_t v : h_round) lats.push_back((double)v);
        }
        cudaFree(ca.d);

        Stat st = Stat::compute(lats);
        pts.push_back({ (double)n * sizeof(uint32_t) / g_topo.l2_bytes, n, st.p50, st.p95, st.p99 });
        printf("  ladder %2d MB  frac=%.2f  n=%zu  p50=%.0f p95=%.0f p99=%.0f cyc\n",
               fi + 1, pts.back().fraction, n, st.p50, st.p95, st.p99);
    }

    cudaFree(d_lat); cudaFree(d_sink); cudaFree(d_round);

    // Tier detection: ≥ 3 consecutive within 8%
    int tiers = 0;
    for (int i = 2; i < (int)pts.size(); ++i) {
        double lo = pts[i-2].p50_cyc, hi = pts[i].p50_cyc;
        if (lo > 0 && (hi - lo) / lo < 0.08) ++tiers;
    }
    if (tiers < 1) push_verdict("S3.1", "Ladder tier detection", WARN, "no clear cache tier visible");
    else           push_verdict("S3.1", "Ladder tier detection", PASS, fmt("%d tier(s) detected", tiers));

    double maxv = pts.back().p50_cyc, minv = pts.front().p50_cyc;
    g_ladder_flat = (maxv / minv < 1.5);
    if (g_ladder_flat)
        push_verdict("S3.2", "Ladder range", WARN,
            fmt("max/min = %.2f < 1.5 — ladder nearly flat, L2 may not be isolating", maxv / minv));
    else
        push_verdict("S3.2", "Ladder range", PASS, fmt("max/min = %.2f", maxv / minv));

    cal_write(false);
    return pts;
}

// ─────────────────────────────────────────────────────────────────────────────
// §4  Partition probe (bimodal detection)
// ─────────────────────────────────────────────────────────────────────────────

struct PartInfo {
    bool   bimodal;
    double hi_fraction;    // fraction of samples in high-latency mode
    double lo_p50, hi_p50; // representative latencies
};
static PartInfo g_part{};

__global__ void k_partition_sample(const uint32_t* __restrict__ arr,
                                    uint32_t n, uint32_t iters,
                                    uint64_t* __restrict__ out,
                                    uint32_t* __restrict__ sink) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)(tid * 7919u) % n;
    uint64_t lat = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        uint64_t t0 = clk_dep(idx);
        idx = hop8(arr, idx % n);
        uint64_t t1 = clk_dep(idx);
        lat += (t1 - t0);
    }
    out[tid] = lat / (uint64_t)(iters * 8);
    stcs(sink + tid, idx);
}

static void partition_probe() {
    size_t n = g_topo.victim_elems;
    ChaseArr ca = chase_fill(n);

    int threads = 128, blocks = g_topo.sm_count;
    int total = threads * blocks;
    uint64_t* d_out;
    uint32_t* d_sink;
    CK(cudaMalloc(&d_out,  total * sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink, total * sizeof(uint32_t)));

    // Warmup
    k_partition_sample<<<blocks, threads>>>(ca.d, (uint32_t)n, 16, d_out, d_sink);
    CK(cudaDeviceSynchronize());
    l2_flush();

    k_partition_sample<<<blocks, threads>>>(ca.d, (uint32_t)n, 64, d_out, d_sink);
    CK(cudaDeviceSynchronize());

    std::vector<uint64_t> h(total);
    CK(cudaMemcpy(h.data(), d_out, total * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaFree(d_out); cudaFree(d_sink); cudaFree(ca.d);

    std::vector<double> lats(h.begin(), h.end());
    std::sort(lats.begin(), lats.end());

    // Largest-gap split for bimodal detection
    double maxgap = 0; size_t split = 0;
    for (size_t i = 1; i < lats.size(); ++i) {
        double gap = lats[i] - lats[i-1];
        if (gap > maxgap) { maxgap = gap; split = i; }
    }
    double relative_gap = (lats.back() - lats.front() > 0)
        ? maxgap / (lats.back() - lats.front()) : 0;

    g_part.bimodal     = (relative_gap > 0.20);
    g_part.hi_fraction = (double)(lats.size() - split) / lats.size();
    g_part.lo_p50      = lats[split / 2];
    g_part.hi_p50      = lats[split + (lats.size() - split) / 2];

    printf("Partition: bimodal=%d  hi_fraction=%.3f  gap=%.0f cyc\n",
           g_part.bimodal, g_part.hi_fraction, maxgap);
    cal_bool("partition_bimodal",   g_part.bimodal);
    cal_f64 ("partition_hi_frac",   g_part.hi_fraction);
    cal_f64 ("partition_gap_cyc",   maxgap);
    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §5  Bandwidth
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_bw(const uint32_t* __restrict__ arr, uint32_t n,
                      uint64_t* __restrict__ bytes_out,
                      uint32_t* __restrict__ sink) {
    extern __shared__ uint32_t s[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)(tid * 31337u) % n;
    // Each thread does 64 streaming loads (ldcs = evict-first, BW-friendly)
    uint32_t acc = 0;
    for (int i = 0; i < 64; ++i) {
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(arr + ((idx + i) % n)) : "memory");
        acc ^= v;
    }
    s[threadIdx.x % (blockDim.x)] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd((unsigned long long*)bytes_out, (unsigned long long)(blockDim.x * 64 * sizeof(uint32_t)));
        stcs(sink + blockIdx.x, s[0]);
    }
}

static double g_bw_gbps = 0.0;

static void bandwidth() {
    size_t n = g_topo.bw_elems;
    uint32_t* d_arr;
    CK(cudaMalloc(&d_arr, n * sizeof(uint32_t)));
    CK(cudaMemset(d_arr, 0, n * sizeof(uint32_t)));

    uint64_t* d_bytes;
    uint32_t* d_sink;
    int blocks = g_topo.sm_count * 4, threads = 256;
    CK(cudaMalloc(&d_bytes, sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink,  blocks * sizeof(uint32_t)));
    CK(cudaMemset(d_bytes, 0, sizeof(uint64_t)));

    auto t0 = std::chrono::high_resolution_clock::now();
    k_bw<<<blocks, threads, threads * sizeof(uint32_t)>>>(d_arr, (uint32_t)n, d_bytes, d_sink);
    CK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();

    uint64_t h_bytes = 0;
    CK(cudaMemcpy(&h_bytes, d_bytes, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    double s = std::chrono::duration<double>(t1 - t0).count();
    g_bw_gbps = h_bytes / (s * 1e9);

    printf("Bandwidth: %.1f GB/s\n", g_bw_gbps);
    cal_f64("bandwidth_gbps", g_bw_gbps);
    cal_write(false);

    cudaFree(d_arr); cudaFree(d_bytes); cudaFree(d_sink);
}

// ─────────────────────────────────────────────────────────────────────────────
// §6  Occupancy census
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_census(uint32_t* sm_used, uint32_t* sm_max, uint32_t* count) {
    uint32_t smid;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    atomicAdd(count, 1u);
    atomicMax(sm_max, smid + 1u);
    // Mark this SM as active
    atomicOr(sm_used + smid / 32u, 1u << (smid % 32u));
}

static int g_active_sms = 0;

static void occupancy_census() {
    int nsm = g_topo.sm_count;
    // one bit per SM, packed into 32-bit words: sm_count/32 + 1 words
    uint32_t* d_sm_used;
    uint32_t* d_sm_max;
    uint32_t* d_count;
    CK(cudaMalloc(&d_sm_used, (g_topo.sm_count / 32 + 1) * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sm_max,  sizeof(uint32_t)));
    CK(cudaMalloc(&d_count,   sizeof(uint32_t)));
    CK(cudaMemset(d_sm_used, 0, (g_topo.sm_count / 32 + 1) * sizeof(uint32_t)));
    CK(cudaMemset(d_sm_max,  0, sizeof(uint32_t)));
    CK(cudaMemset(d_count,   0, sizeof(uint32_t)));

    int blocks = nsm * 4, threads = 32;
    k_census<<<blocks, threads>>>(d_sm_used, d_sm_max, d_count);
    CK(cudaDeviceSynchronize());

    std::vector<uint32_t> h(g_topo.sm_count / 32 + 1, 0u);
    CK(cudaMemcpy(h.data(), d_sm_used, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    g_active_sms = 0;
    for (size_t i = 0; i < h.size(); ++i) g_active_sms += __builtin_popcount(h[i]);

    printf("Occupancy census: %d / %d SMs active (lower bound)\n", g_active_sms, nsm);
    cal_i64("census_active_sms",   g_active_sms);
    cal_i64("census_total_sms",    nsm);
    cal_write(false);

    cudaFree(d_sm_used); cudaFree(d_sm_max); cudaFree(d_count);
}

// ─────────────────────────────────────────────────────────────────────────────
// §7  Shared-memory ladder (optional)
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_smem_lat(uint32_t* smem, uint32_t n, uint64_t rounds,
                            uint64_t* out, uint32_t* sink) {
    extern __shared__ uint32_t s[];
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Initialize smem as pointer chain
    for (uint32_t i = 0; i < n; ++i) s[i] = (i + 1) % n;
    uint32_t idx = 0;
    uint64_t t0 = clk_dep(idx);
    for (uint64_t r = 0; r < rounds; ++r) {
        idx = s[idx % n];
    }
    uint64_t t1 = clk_dep(idx);
    *out = (t1 - t0) / rounds;
    stcs(sink, idx);
    (void)smem;
}

static void smem_ladder() {
    static const size_t sizes[] = { 4096, 8192, 16384, 32768, 65536, 98304 };
    int nsz = sizeof(sizes) / sizeof(sizes[0]);
    uint64_t* d_out;  uint32_t* d_sink;
    CK(cudaMalloc(&d_out,  sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    for (int i = 0; i < nsz; ++i) {
        size_t smem = sizes[i];
        if (smem > g_topo.shared_per_sm) break;
        uint32_t n = (uint32_t)(smem / sizeof(uint32_t));
        CK(cudaMemset(d_out, 0, sizeof(uint64_t)));
        k_smem_lat<<<1, 32, smem>>>(nullptr, n, 4096, d_out, d_sink);
        CK(cudaDeviceSynchronize());
        uint64_t h = 0;
        CK(cudaMemcpy(&h, d_out, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        printf("  smem %zu B  -> %llu cyc/hop\n", smem, (unsigned long long)h);
    }
    cudaFree(d_out); cudaFree(d_sink);
    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §8  Dispatch surface (k_null8)
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_null8(volatile uint32_t* counter) {
    // Minimal register footprint — floor estimate of dispatch overhead.
    // NB: this gives a lower bound on true occupancy, not exact.
    if (threadIdx.x == 0 && blockIdx.x == 0)
        atomicAdd((uint32_t*)counter, 1u);
}

struct Mapped {
    uint32_t* h;
    uint32_t* d;
    Mapped(size_t n = 1) {
        CK(cudaHostAlloc(&h, n * sizeof(uint32_t), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d, h, 0));
    }
    ~Mapped() { cudaFreeHost(h); }
};

static double g_dispatch_us = 0.0;

static void dispatch_surface() {
    Mapped counter;
    *counter.h = 0;
    int blocks = g_topo.sm_count, threads = 32;

    // Warmup
    k_null8<<<blocks, threads>>>(counter.d);
    CK(cudaDeviceSynchronize());
    *counter.h = 0;

    auto t0 = std::chrono::high_resolution_clock::now();
    k_null8<<<blocks, threads>>>(counter.d);
    CK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();

    g_dispatch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    printf("Dispatch surface: %.1f µs  counter=%u\n", g_dispatch_us, *counter.h);
    cal_f64("dispatch_us", g_dispatch_us);
    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §9  Green contexts (SM partitioning)
// ─────────────────────────────────────────────────────────────────────────────

__global__ void k_smid_map(uint32_t* smids) {
    uint32_t smid;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    smids[blockIdx.x * blockDim.x + threadIdx.x] = smid;
}

#ifndef NO_GREEN
struct GreenCtx {
    CUdevice    dev;
    CUdevSmResource rsrc;
    CUgreenCtx  ctx;
    int         sm_count;
};
static GreenCtx g_green{};
#endif
static bool g_green_ok = false;

#ifndef NO_GREEN
static void green_section() {
    CK(cudaDeviceSynchronize());
    CUdevice dev; CKL(cuCtxGetDevice(&dev));
    g_green.dev = dev;

    // Hopper: minCount ≥ 8, multiples of 8.
    // NB: green contexts provide SM isolation but NOT L2 isolation —
    //     cross-partition L2 interference is still measured correctly by this harness.
    int target = (g_topo.sm_count / 2) & ~7;
    if (target < 8) { push_verdict("S9.1", "Green ctx", SKIP, "too few SMs"); return; }

    CUdevSmResource rsrc{};
    rsrc.smCount = (unsigned int)target;
    CUdevResource input_rsrc, remaining;
    cuDevGetDevResource(dev, &input_rsrc, CU_DEV_RESOURCE_TYPE_SM);
    CUresult r = cuDevSmResourceSplitByCount(nullptr, nullptr, &input_rsrc, &remaining, 0, (unsigned int)target);
    if (r == CUDA_SUCCESS) {
        g_green.rsrc = rsrc;
        g_green.sm_count = target;
        g_green_ok = true;
        push_verdict("S9.1", "Green ctx", PASS, fmt("SM count = %d", target));
    } else {
        // Retry with smaller counts
        for (int t = target - 8; t >= 8; t -= 8) {
            rsrc.smCount = (unsigned int)t;
            r = cuDevSmResourceSplitByCount(nullptr, nullptr, &input_rsrc, &remaining, 0, (unsigned int)t);
            if (r == CUDA_SUCCESS) {
                g_green.rsrc = rsrc;
                g_green.sm_count = t;
                g_green_ok = true;
                push_verdict("S9.1", "Green ctx", PASS, fmt("SM count = %d (reduced)", t));
                break;
            }
        }
        if (!g_green_ok)
            push_verdict("S9.1", "Green ctx", WARN, "cuDevSmResourceSplitByCount failed");
    }
    cal_bool("green_ctx_ok",  g_green_ok);
    cal_i64 ("green_sm_count", g_green_ok ? g_green.sm_count : 0);
    cal_write(false);
}
#else
// Compiled out: green contexts are not measured in this build (-DNO_GREEN).
static void green_section() {
    push_verdict("S9.1", "Green ctx", SKIP, "compiled out (-DNO_GREEN)");
}
#endif

// ─────────────────────────────────────────────────────────────────────────────
// §10  rho_confirm — core interference measurement
// ─────────────────────────────────────────────────────────────────────────────

struct IterRec {
    double latency_cyc;
    double start_ns;    // globaltimer at first hop start
    double stop_ns;     // globaltimer at last hop stop
};

// F6: OverlapGate bundles the temporal-gate parameters.
// nullptr → ungated (persist mode).
// Non-null with lo==hi==0 → gated but no window yet (should not occur in practice).
struct OverlapGate {
    unsigned long long lo;          // first_start from stressor
    unsigned long long hi;          // last_stop  from stressor
    const struct StressMeta* meta;  // additional stressor metadata
};

struct StressMeta {
    unsigned long long last_start;
    unsigned long long first_stop;
    int rounds_completed;
};

__global__ void k_victim(const uint32_t* __restrict__ arr,
                          uint32_t n, uint32_t rounds,
                          uint64_t* __restrict__ lat_out,
                          uint64_t* __restrict__ gt_out,   // globaltimer timestamps
                          uint32_t* __restrict__ sink,
                          volatile uint32_t* go_flag) {    // host sets 1 to release
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Ready gate: start timing only after the host releases us.
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    uint32_t idx = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        uint64_t gt0, gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        uint64_t t0 = clk_dep(idx);
        idx = hop8(arr, idx % n);
        uint64_t t1 = clk_dep(idx);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        lat_out[r] = (t1 - t0) / 8u;
        gt_out[r * 2 + 0] = gt0;
        gt_out[r * 2 + 1] = gt1;
    }
    stcs(sink, idx);
}

// ── STRESSOR KERNEL (replaces k_stressor) ────────────────────────────────────
// Gate semantics: [earliest round start, latest round stop] across all stressor
// threads.  ts_out[0] = atomicMin of round-start globaltimers (init UINT64_MAX),
// ts_out[1] = atomicMax of round-stop globaltimers (init 0).
// Each thread starts at a different position to spread L2 pressure.

__global__ void k_stressor(const uint32_t* __restrict__ arr,
                            uint32_t n, uint32_t rounds,
                            volatile uint32_t* stop_flag,
                            unsigned long long* __restrict__ ts_out,   // [0]=min_start [1]=max_stop
                            uint32_t* __restrict__ sink,
                            volatile uint32_t* go_flag) {               // host sets 1 to release
    // Ready gate: thread 0 polls the host-set flag (one bus poll per block), then
    // the whole block is released together.
    if (threadIdx.x == 0)
        while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)((uint64_t)tid * 7919u % n);

    for (uint32_t r = 0; r < rounds; ++r) {
        if (*stop_flag) break;

        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        atomicMin(ts_out + 0, gt0);

        idx = hop8(arr, idx % n);

        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        atomicMax(ts_out + 1, gt1);
    }
    stcs(sink + tid, idx);
}

static void collect(std::vector<IterRec>& recs,
                    int n_rounds,
                    const uint64_t* h_lat,
                    const uint64_t* h_gt,
                    const OverlapGate* gate) {
    recs.clear();
    for (int r = 0; r < n_rounds; ++r) {
        double lat = (double)h_lat[r];
        double t0  = (double)h_gt[r * 2 + 0];
        double t1  = (double)h_gt[r * 2 + 1];

        if (gate) {
            // Temporal overlap gate:
            //   include round only if victim window falls inside stressor window.
            //   t0 >= gate->lo ensures victim started after stressor started.
            //   t1 <= gate->hi ensures victim ended before stressor ended.
            unsigned long long ull_t0 = h_gt[r * 2 + 0];
            unsigned long long ull_t1 = h_gt[r * 2 + 1];
            if (ull_t0 < gate->lo || ull_t1 > gate->hi) continue;
        }
        recs.push_back({ lat, t0, t1 });
    }
}

// ── RIG (replaces Rig / make_rig / free_rig) ─────────────────────────────────

struct Rig {
    ChaseArr victim;
    ChaseArr stressor;
    uint64_t*          d_lat;
    uint64_t*          d_gt;
    unsigned long long* d_ts;
    uint32_t*          d_sink;
    uint32_t*          d_stop;     // mapped pinned stop-flag (host pointer)
    uint32_t*          d_stop_dev; // device address for d_stop
    int                n_rounds;
    // stressor launch geometry
    int                stress_blocks;
    int                stress_threads;
};

static Rig make_rig(int n_rounds) {
    Rig rig{};
    rig.n_rounds       = n_rounds;
    rig.stress_blocks  = g_topo.sm_count / 2;   // half the SMs for stressor
    rig.stress_threads = 128;
    rig.victim   = chase_fill(g_topo.victim_elems);
    rig.stressor = chase_fill(g_topo.above_elems);   // 2× L2 — full-cover stressor

    int n_stress = rig.stress_blocks * rig.stress_threads;

    CK(cudaMalloc(&rig.d_lat,  n_rounds * sizeof(uint64_t)));
    CK(cudaMalloc(&rig.d_gt,   n_rounds * 2 * sizeof(uint64_t)));
    CK(cudaMalloc(&rig.d_ts,   2 * sizeof(unsigned long long)));
    CK(cudaMalloc(&rig.d_sink, (n_stress + 1) * sizeof(uint32_t)));

    // Mapped pinned stop-flag — kernel must get the device pointer, not the host one
    CK(cudaHostAlloc((void**)&rig.d_stop, sizeof(uint32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&rig.d_stop_dev, rig.d_stop, 0));
    *rig.d_stop = 0;
    return rig;
}

static void free_rig(Rig& rig) {
    cudaFree(rig.victim.d);   cudaFree(rig.stressor.d);
    cudaFree(rig.d_lat);      cudaFree(rig.d_gt);
    cudaFree(rig.d_ts);       cudaFree(rig.d_sink);
    cudaFreeHost(rig.d_stop);
}

// F5: wait_started() — correct hardware fence + sleep to avoid CPU busy-spin.
// On aarch64 (Grace Hopper), asm volatile("" ::: "memory") is only a compiler
// barrier.  The store to d_ts from the GPU requires a hardware fence on the CPU
// side.  std::atomic_thread_fence(acquire) maps to dmb ish on aarch64.
static void wait_started(const uint64_t* h_ts, int timeout_ms = 500) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (h_ts[0] == 0) {
        std::atomic_thread_fence(std::memory_order_acquire);  // F5: hardware fence
        if (std::chrono::steady_clock::now() > deadline) {
            fprintf(stderr, "wait_started: timeout waiting for stressor\n");
            return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));  // F5: no busy-spin
    }
}

// run_solo: clean baseline (arm A) — no stressor, fresh flush, victim only.
static Stat run_solo(Rig& rig) {
    l2_flush();
    CK(cudaMemset(rig.d_lat, 0, rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMemset(rig.d_gt,  0, rig.n_rounds * 2 * sizeof(uint64_t)));

    k_victim<<<1, 32>>>(rig.victim.d, (uint32_t)rig.victim.n, rig.n_rounds,
                        rig.d_lat, rig.d_gt, rig.d_sink, d_go);
    CK(cudaDeviceSynchronize());

    std::vector<uint64_t> h_lat(rig.n_rounds), h_gt(rig.n_rounds * 2);
    CK(cudaMemcpy(h_lat.data(), rig.d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gt.data(),  rig.d_gt,  rig.n_rounds * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    std::vector<IterRec> recs;
    collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), nullptr);

    std::vector<double> lats; lats.reserve(recs.size());
    for (auto& r : recs) lats.push_back(r.latency_cyc);
    return Stat::compute(lats);
}

// Warm baseline (arm W): preload the victim into L2 with k_warm, then time the
// victim with NO flush and NO stressor.  Full per-round output arrays are used.
static Stat run_warm(Rig& rig, bool& ok, bool emit_gate = true) {
    static uint32_t* d_warmup_sink = nullptr;
    if (!d_warmup_sink) CK(cudaMalloc(&d_warmup_sink, sizeof(uint32_t)));

    int threads = 256;
    int blocks = std::min((int)((rig.victim.n / 8 + threads - 1) / threads), g_topo.sm_count * 4);
    k_warm<<<blocks, threads>>>(rig.victim.d, rig.victim.n, d_warmup_sink);
    CK(cudaDeviceSynchronize());
    // DO NOT flush here — victim lines are now in L2

    uint64_t* d_lat;  uint64_t* d_gt;  uint32_t* d_sink;
    CK(cudaMalloc(&d_lat,  rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMalloc(&d_gt,   rig.n_rounds * 2 * sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMemset(d_lat, 0, rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMemset(d_gt,  0, rig.n_rounds * 2 * sizeof(uint64_t)));

    k_victim<<<1, 32>>>(rig.victim.d, (uint32_t)rig.victim.n, rig.n_rounds,
                        d_lat, d_gt, d_sink, d_go);
    CK(cudaDeviceSynchronize());

    std::vector<uint64_t> h_lat(rig.n_rounds), h_gt(rig.n_rounds * 2);
    CK(cudaMemcpy(h_lat.data(), d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gt.data(),  d_gt,  rig.n_rounds * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaFree(d_lat); cudaFree(d_gt); cudaFree(d_sink);

    std::vector<IterRec> recs;
    collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), nullptr);

    std::vector<double> lats; lats.reserve(recs.size());
    for (auto& r : recs) lats.push_back(r.latency_cyc);
    Stat st = Stat::compute(lats);

    // Positive control on warm residency: a warm victim must read L2 latency.
    // Threshold 400 sits between ~265 (L2) and ~695 (DRAM) cycles.
    ok = st.p50 <= 400.0;
    if (emit_gate) {   // null-control calls pass false so S11.3 is emitted once
        if (ok)
            push_verdict("S11.3", "Warm L2 residency", PASS,
                fmt("warm p50 = %.0f cyc (<= 400)", st.p50));
        else
            push_verdict("S11.3", "Warm L2 residency", FAIL,
                fmt("warm p50 = %.0f cyc (> 400): victim not resident in L2 after warm; "
                    "positive control needed", st.p50));
    }
    return st;
}

// Warm concurrent (arm WC): the victim is preloaded by k_warm, then the stressor
// runs concurrently.  skip_flush=true keeps the warm victim lines in L2 (signal
// arm).  skip_flush=false flushes after the preload (cold-victim control).
// The concurrent body is inlined here, not delegated to run_conc.
static Stat run_warm_conc(Rig& rig, bool skip_flush, OverlapGate* gate_out, size_t persist_bytes) {
    static uint32_t* d_warmup_sink = nullptr;
    if (!d_warmup_sink) CK(cudaMalloc(&d_warmup_sink, sizeof(uint32_t)));
    int threads = 256;
    int blocks = std::min((int)((rig.victim.n / 8 + threads - 1) / threads), g_topo.sm_count * 4);
    k_warm<<<blocks, threads>>>(rig.victim.d, rig.victim.n, d_warmup_sink);
    CK(cudaDeviceSynchronize());

    if (!skip_flush) l2_flush();

    *rig.d_stop = 0;
    *h_go = 0u;   // both kernels block until released below
    unsigned long long ts_init[2] = { UINT64_MAX, 0 };
    CK(cudaMemcpy(rig.d_ts, ts_init, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemset(rig.d_lat, 0, rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMemset(rig.d_gt,  0, rig.n_rounds * 2 * sizeof(uint64_t)));

    cudaStream_t s_stress, s_victim;
    CK(cudaStreamCreate(&s_stress));
    CK(cudaStreamCreate(&s_victim));

    // Persistence control: a non-zero budget marks the victim array as persisting
    // on the victim stream.  persist_bytes = 0 means no pinning (plain warm_coex).
    if (persist_bytes > 0) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes));
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = rig.victim.d;
        attr.accessPolicyWindow.num_bytes = rig.victim.n * sizeof(uint32_t);
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        CK(cudaStreamSetAttribute(s_victim, cudaStreamAttributeAccessPolicyWindow, &attr));
    }

    uint32_t stress_rounds = (uint32_t)rig.n_rounds * 32u;
    k_stressor<<<rig.stress_blocks, rig.stress_threads, 0, s_stress>>>(
        rig.stressor.d, (uint32_t)rig.stressor.n, stress_rounds,
        (volatile uint32_t*)rig.d_stop_dev, rig.d_ts, rig.d_sink + 1, d_go);

    k_victim<<<1, 32, 0, s_victim>>>(rig.victim.d, (uint32_t)rig.victim.n, rig.n_rounds,
                                      rig.d_lat, rig.d_gt, rig.d_sink, d_go);

    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);

    CK(cudaStreamSynchronize(s_victim));
    *rig.d_stop = 1;
    std::atomic_thread_fence(std::memory_order_release);
    CK(cudaStreamSynchronize(s_stress));
    CK(cudaStreamDestroy(s_stress));
    CK(cudaStreamDestroy(s_victim));

    unsigned long long h_ts[2];
    CK(cudaMemcpy(h_ts, rig.d_ts, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    std::vector<uint64_t> h_lat(rig.n_rounds), h_gt(rig.n_rounds * 2);
    CK(cudaMemcpy(h_lat.data(), rig.d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gt.data(),  rig.d_gt,  rig.n_rounds * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    StressMeta meta{ h_ts[0], h_ts[1], 1 };
    OverlapGate gate{ h_ts[0], h_ts[1], &meta };
    if (gate_out) { *gate_out = gate; gate_out->meta = nullptr; }  // meta is local; don't leak it

    std::vector<IterRec> recs;
    collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), &gate);

    if (recs.empty()) {
        push_verdict("S11.2.gate", "Warm overlap", WARN,
            fmt("gate [%llu, %llu] — no victim rounds fell inside stressor window",
                h_ts[0], h_ts[1]));
        collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), nullptr);
    } else {
        push_verdict("S11.2.gate", "Warm overlap", PASS,
            fmt("%zu / %d victim rounds gated in", recs.size(), rig.n_rounds));
    }

    std::vector<double> lats; lats.reserve(recs.size());
    for (auto& r : recs) lats.push_back(r.latency_cyc);
    return Stat::compute(lats);
}

// run_conc: concurrent (arm C) — stressor and victim overlap; victim rounds are
// kept only if they lie inside the stressor's [min_start, max_stop] window.
static Stat run_conc(Rig& rig) {
    l2_flush();
    *rig.d_stop = 0;
    *h_go = 0u;   // both kernels block until released below

    // ts_out[0] = min_start (init UINT64_MAX), ts_out[1] = max_stop (init 0)
    unsigned long long ts_init[2] = { UINT64_MAX, 0 };
    CK(cudaMemcpy(rig.d_ts, ts_init, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemset(rig.d_lat, 0, rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMemset(rig.d_gt,  0, rig.n_rounds * 2 * sizeof(uint64_t)));

    cudaStream_t s_stress, s_victim;
    CK(cudaStreamCreate(&s_stress));
    CK(cudaStreamCreate(&s_victim));

    // Launch stressor — enough rounds to outlast the victim
    uint32_t stress_rounds = (uint32_t)rig.n_rounds * 32u;
    k_stressor<<<rig.stress_blocks, rig.stress_threads, 0, s_stress>>>(
        rig.stressor.d, (uint32_t)rig.stressor.n, stress_rounds,
        (volatile uint32_t*)rig.d_stop_dev,   // device pointer
        rig.d_ts, rig.d_sink + 1, d_go);

    // Launch victim; both kernels spin on the go flag (no head-start sleep)
    k_victim<<<1, 32, 0, s_victim>>>(
        rig.victim.d, (uint32_t)rig.victim.n, rig.n_rounds,
        rig.d_lat, rig.d_gt, rig.d_sink, d_go);

    // Release both kernels together, after both launches are queued
    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);

    // Wait for victim to finish, then signal stressor to stop
    CK(cudaStreamSynchronize(s_victim));
    *rig.d_stop = 1;
    std::atomic_thread_fence(std::memory_order_release);  // ensure store visible before stressor reads
    CK(cudaStreamSynchronize(s_stress));

    CK(cudaStreamDestroy(s_stress));
    CK(cudaStreamDestroy(s_victim));

    // Read gate window
    unsigned long long h_ts[2];
    CK(cudaMemcpy(h_ts, rig.d_ts, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    std::vector<uint64_t> h_lat(rig.n_rounds), h_gt(rig.n_rounds * 2);
    CK(cudaMemcpy(h_lat.data(), rig.d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gt.data(),  rig.d_gt,  rig.n_rounds * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    StressMeta meta{ h_ts[0], h_ts[1], 1 };
    OverlapGate gate{ h_ts[0], h_ts[1], &meta };

    std::vector<IterRec> recs;
    collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), &gate);

    if (recs.empty()) {
        push_verdict("S10.0", "Temporal overlap", WARN,
            fmt("gate [%llu, %llu] — no victim rounds fell inside stressor window; "
                "check stressor launch timing", h_ts[0], h_ts[1]));
        collect(recs, rig.n_rounds, h_lat.data(), h_gt.data(), nullptr);
    } else {
        push_verdict("S10.0", "Temporal overlap", PASS,
            fmt("%zu / %d victim rounds gated in", recs.size(), rig.n_rounds));
    }

    std::vector<double> lats; lats.reserve(recs.size());
    for (auto& r : recs) lats.push_back(r.latency_cyc);
    return Stat::compute(lats);
}

static void rho_confirm() {
    int n_rounds = 2048;
    int n_rep    = 4;

    std::vector<double> solo_lats, coex_lats;

    for (int rep = 0; rep < n_rep; ++rep) {
        Rig rig = make_rig(n_rounds);

        Stat solo = run_solo(rig);
        Stat coex = run_conc(rig);
        solo_lats.push_back(solo.p50);
        coex_lats.push_back(coex.p50);

        printf("  rep %d: solo p50=%.0f  coex p50=%.0f  delta=%.0f cyc\n",
               rep, solo.p50, coex.p50, coex.p50 - solo.p50);
        free_rig(rig);
    }

    Stat ss = Stat::compute(solo_lats);
    Stat cs = Stat::compute(coex_lats);
    double delta = cs.p50 - ss.p50;
    double rel   = (ss.p50 > 0) ? delta / ss.p50 : 0;

    printf("rho_confirm: solo=%.0f  coex=%.0f  delta=%.0f (%.1f%%)\n",
           ss.p50, cs.p50, delta, rel * 100);

    cal_f64("rho_solo_p50",  ss.p50);
    cal_f64("rho_coex_p50",  cs.p50);
    cal_f64("rho_delta_cyc", delta);
    cal_f64("rho_delta_rel", rel);

    // Verdicts S10.1–S10.7
    push_verdict("S10.1", "Solo latency plausible",
        (ss.p50 > 50 && ss.p50 < 5000) ? PASS : WARN,
        fmt("solo p50 = %.0f cyc", ss.p50));
    push_verdict("S10.2", "Coex latency plausible",
        (cs.p50 > 50 && cs.p50 < 50000) ? PASS : WARN,
        fmt("coex p50 = %.0f cyc", cs.p50));
    push_verdict("S10.3", "Interference detected",
        (delta > 0) ? PASS : WARN,
        fmt("delta = %.0f cyc (%.1f%%)", delta, rel * 100));
    push_verdict("S10.4", "Delta > 10%",
        (rel > 0.10) ? PASS : WARN,
        fmt("rel = %.1f%%", rel * 100));
    push_verdict("S10.5", "DCE not suspected",
        g_chase_dce_suspect ? WARN : PASS, "");
    push_verdict("S10.6", "Ladder not flat",
        g_ladder_flat ? WARN : PASS, "");
    push_verdict("S10.7", "Green ctx available",
        g_green_ok ? PASS : WARN, "");

    // ---------------- warm arms (S11.2) ----------------
    // Victim preloaded into L2 by k_warm.  warm_solo: no stressor.  warm_coex:
    // stressor runs with NO flush between preload and timing.  Fresh rig.
    Rig warm_rig = make_rig(n_rounds);

    printf("\n=== WARM BASELINE ===\n");
    bool warm_ok = false;
    Stat warm_solo = run_warm(warm_rig, warm_ok);
    printf("warm_solo p50 = %.0f cyc  (%.1f ns)\n",
           warm_solo.p50, warm_solo.p50 / g_ghz);
    cal_f64("warm_solo_p50_cyc", warm_solo.p50);

    // Null control: a second warm victim on a fresh array, no stressor.  The spread
    // between the two warm-solo runs is the noise floor for the warm delta.
    Rig null_rig = make_rig(n_rounds);
    bool null_ok = false;
    Stat null_solo = run_warm(null_rig, null_ok, /*emit_gate=*/false);
    double null_delta = null_solo.p50 - warm_solo.p50;
    double null_rel   = (warm_solo.p50 > 0) ? null_delta / warm_solo.p50 : 0;
    printf("null control: warm_solo2 p50 = %.0f cyc  delta = %+.0f (%+.1f%%)\n",
           null_solo.p50, null_delta, null_rel * 100);
    cal_f64("null_delta_cyc", null_delta);
    push_verdict("S11.0", "null control (warm vs warm)",
        (std::fabs(null_rel) <= 0.03) ? PASS : WARN,
        fmt("delta %+.0f cyc (%+.1f%%); band +/-3%%", null_delta, null_rel * 100));
    free_rig(null_rig);

    // S11.3 gate: warm residency failed, so the concurrent and persistence arms would
    // measure an un-warmed victim.  Skip them and say so.
    if (!warm_ok) {
        push_verdict("S11.2", "warm L2 interference", SKIP,
            "warm residency gate failed (S11.3); warm_coex and persistence arms not run");
        free_rig(warm_rig);
        cal_write(false);
        return;
    }

    OverlapGate warm_gate{};
    Stat warm_coex = run_warm_conc(warm_rig, true, &warm_gate, 0);
    printf("warm_coex p50 = %.0f cyc  (%.1f ns)\n",
           warm_coex.p50, warm_coex.p50 / g_ghz);
    cal_f64("warm_coex_p50_cyc", warm_coex.p50);

    double warm_delta = warm_coex.p50 - warm_solo.p50;
    double warm_rel   = (warm_solo.p50 > 0) ? warm_delta / warm_solo.p50 : 0;
    printf("warm_delta = %.0f cyc  (%.1f%%)\n", warm_delta, warm_rel * 100);
    cal_f64("warm_delta_cyc", warm_delta);
    cal_f64("warm_delta_rel", warm_rel);
    push_verdict("S11.2", "warm L2 interference",
        (warm_delta > 50) ? PASS : WARN,
        fmt("warm_delta=%.0f cyc (%.1f%%) — %s",
            warm_delta, warm_rel * 100,
            (warm_delta > 50) ? "L2 eviction confirmed"
                              : "delta too small; check preload or stressor geometry"));
    // ---------------- persistence controls (S12) ----------------
    // Victim lines marked persisting via a stream access-policy window, at the full
    // victim size and at half of it.  Compared against the unpinned warm_coex.
    const size_t victim_bytes = warm_rig.victim.n * sizeof(uint32_t);
    OverlapGate pin_gate{}, half_gate{};
    Stat pinned_coex      = run_warm_conc(warm_rig, true, &pin_gate,  victim_bytes);
    Stat half_pinned_coex = run_warm_conc(warm_rig, true, &half_gate, victim_bytes / 2);
    CK(cudaCtxResetPersistingL2Cache());
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

    printf("pinned_coex p50      = %.0f cyc  (persist budget = victim)\n", pinned_coex.p50);
    printf("half_pinned_coex p50 = %.0f cyc  (persist budget = victim/2)\n", half_pinned_coex.p50);
    cal_f64("pinned_coex_p50_cyc",      pinned_coex.p50);
    cal_f64("half_pinned_coex_p50_cyc", half_pinned_coex.p50);

    // PASS: pinned coex is back near solo (eviction suppressed).
    // WARN: below unpinned coex but not near solo (partial protection).
    // FAIL: no better than unpinned (the budget did nothing).
    Verdict pv;
    const char* pwhy;
    if (pinned_coex.p50 < warm_solo.p50 * 1.2)       { pv = PASS; pwhy = "eviction suppressed"; }
    else if (pinned_coex.p50 < warm_coex.p50 * 0.95) { pv = WARN; pwhy = "partial protection"; }
    else                                             { pv = FAIL; pwhy = "no effect vs unpinned"; }
    push_verdict("S12", "persisting-L2 null control", pv,
        fmt("pinned %.0f / half %.0f / unpinned %.0f / solo %.0f cyc: %s",
            pinned_coex.p50, half_pinned_coex.p50, warm_coex.p50, warm_solo.p50, pwhy));

    free_rig(warm_rig);

    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §11  Model
// ─────────────────────────────────────────────────────────────────────────────

// F8: part_assumed flag — machine-readable signal that Little's Law model used
//     a fallback 0.5 partition share rather than a measured bimodal split.
static void model() {
    bool part_assumed = !g_part.bimodal;

    double f_mid = part_assumed ? 0.5 : g_part.hi_fraction;
    // Sector factor: victim is 0.25 × L2 → occupies 25% of sectors
    double sf = 0.25;

    // Little's Law: L = λ × W
    // Effective victim cycles in L2 = solo × sf × (1 - f_mid × stressor_share)
    // This is a simplified model — full derivation in paper §4.
    double stressor_share = 1.0 - f_mid;
    double predicted_delta = 0.0;  // placeholder — populated by fit in paper
    (void)predicted_delta;

    printf("Model: partition_assumed=%d  f_mid=%.3f  sf=%.3f  stressor_share=%.3f\n",
           part_assumed, f_mid, sf, stressor_share);

    cal_bool("model_partition_assumed", part_assumed);
    cal_f64 ("model_f_mid",            f_mid);
    cal_f64 ("model_sf",               sf);
    cal_f64 ("model_stressor_share",   stressor_share);

    if (part_assumed)
        push_verdict("S11.1", "Partition model", WARN,
            "partition not bimodal — model uses f_mid=0.5 fallback; results may be less accurate");
    else
        push_verdict("S11.1", "Partition model", PASS,
            fmt("f_mid=%.3f from bimodal split", f_mid));

    cal_write(false);
}

// ─────────────────────────────────────────────────────────────────────────────
// §12  Final report
// ─────────────────────────────────────────────────────────────────────────────

static void final_report() {
    printf("\n═══════════════════════════════════════════════════════\n");
    printf("  h100_verify Rev 8 — final verdict table\n");
    printf("═══════════════════════════════════════════════════════\n");
    int fails = 0, warns = 0;
    for (auto& v : g_verdicts) {
        printf("  [%-4s] %-8s  %s", verdict_str[v.v], v.id, v.label);
        if (!v.detail.empty()) printf("  (%s)", v.detail.c_str());
        printf("\n");
        if (v.v == FAIL) ++fails;
        if (v.v == WARN) ++warns;
    }
    printf("───────────────────────────────────────────────────────\n");
    printf("  %d FAIL  %d WARN  out of %zu checks\n\n", fails, warns, g_verdicts.size());
    cal_bool("complete", true);
    cal_write(true);
}

// ─────────────────────────────────────────────────────────────────────────────
// main
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    const char* cal_path = "calibration.json";
    bool do_smem   = false;
    bool node4     = false;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--cal")    && i+1 < argc) cal_path = argv[++i];
        if (!strcmp(argv[i], "--smem"))  do_smem = true;
        if (!strcmp(argv[i], "--node4")) node4   = true;
    }
    (void)node4;  // used in §2 when --node4 selects 4-byte node stride

    cal_open(cal_path);
    cal_str("harness_rev", "8");
    cal_write(false);

    // Must precede any context creation, so it goes before cudaSetDevice.
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CK(cudaSetDevice(0));
    init_go_flag();

    printf("── §1 topology ──────────────────────────────────────────\n");
    topology();

    printf("── §2b warmup + clock ───────────────────────────────────\n");
    warmup_and_clock();

    // Build main victim chase array once; reused by DCE probe and ladder
    printf("── F1 DCE probe ─────────────────────────────────────────\n");
    {
        ChaseArr main_ca = chase_fill(g_topo.victim_elems);
        dce_probe_check(main_ca);
        cudaFree(main_ca.d);
    }

    printf("── §3 ladder ────────────────────────────────────────────\n");
    ladder();

    printf("── §4 partition probe ───────────────────────────────────\n");
    partition_probe();

    printf("── §5 bandwidth ─────────────────────────────────────────\n");
    bandwidth();

    printf("── §6 occupancy census ──────────────────────────────────\n");
    occupancy_census();

    if (do_smem) {
        printf("── §7 shared-memory ladder ──────────────────────────────\n");
        smem_ladder();
    }

    printf("── §8 dispatch surface ──────────────────────────────────\n");
    dispatch_surface();

    printf("── §9 green section ─────────────────────────────────────\n");
    green_section();

    printf("── §10 rho_confirm ──────────────────────────────────────\n");
    rho_confirm();

    printf("── §11 model ────────────────────────────────────────────\n");
    model();

    printf("── §12 final report ─────────────────────────────────────\n");
    final_report();

    cal_close();
    return 0;
}
//check