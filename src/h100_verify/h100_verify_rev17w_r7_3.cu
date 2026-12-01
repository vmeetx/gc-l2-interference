// Rev17w_r7.3 — NOT COMPILED LOCALLY. Base = h100_verify_rev17w_r7_2.cu (sha256 16dc746e1ddac3d3).
// r7.3 changes only the real-aggressor path (--stressor-kind != chase) plus one new flag (--gemm-m); every
// w6 __global__ body is unchanged and the default path is r7.2's (= w6's). Edits tagged "r7.3":
//   residency handshake (new victim kernel k_concurrent_hops_rs, real path only) replaces the 1 ms sleep;
//   coverage / max gap / first-launch ratio / achieved GB/s / eff_clock_MHz / residency in dose.tsv;
//   %smid census in k_copy_f4 and k_fma_loop -> aggressor_smids.tsv; new kinds chase_real (positive control:
//   the unmodified k_stressor relaunched through this path), none (no-aggressor control), and, with
//   -DWITH_CUBLAS only, gemv_bf16 / gemm_bf16 (Llama-3.1-8B QKV, K=4096, N=6144; --gemm-m M).
// Frozen build flags (gate: scripts/gate_r7.sh build3):
//   nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN [-DWITH_CUBLAS -lcublas] h100_verify_rev17w_r7_3.cu
//
// Rev17w_r7.2 — NOT COMPILED LOCALLY. Base = h100_verify_rev17w_r7.cu (sha256 61ffe1cbf20597ce).
// r7.2 adds, all opt-in and host-side (no __global__ body changes; edits tagged "r7.2"):
//   --victim-pad-mb P   hold P MiB (positive multiple of 2) allocated just before the W50 victim
//   --victim-xor-kb K   store the W50 victim chain with address bit log2(K*1024) flipped (K pow2 >= 4)
// plus: chase_fill_private's non-Linux branch is now #error; PrivRng state is value-initialised.
// Frozen build flags (gate: scripts/gate_r7.sh):
//   SHA=$(sha256sum h100_verify_rev17w_r7_2.cu | cut -c1-16)
//   nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN -DSRC_SHA=\"$SHA\" h100_verify_rev17w_r7_2.cu -o h100_verify_rev17w_r7_2
//
// Rev17w_r7 — NOT COMPILED LOCALLY. Base = h100_verify_rev17w.cu round 6 ("r6", sha256 prefix
// 12c922919f6c51da, the source of the gated w6 binary). r7 adds opt-in flags only; with none of
// them given, k_concurrent_hops and k_stressor are untouched and the host path makes the same
// RNG calls, allocations and launches in the same order as r6. Every r7 edit is tagged "r7".
//   --chain-seed N / --stressor-seed M   (B1, F81)      --dup-first-level [--dup-skip-warm] (B2)
//   --stressor-stamp-every N             (B3, W8)       --flag-poll-every N / --ts-atomics-off /
//   --flag-offset BYTES                  (B4, F24)      --stressor-kind {chase,copy,gemv,fma} with
//   --stressor-prelaunch K / --stressor-max-launches L  (B5; gemv needs -DWITH_CUBLAS -lcublas)
// Cluster compile (r6 command; add "-DWITH_CUBLAS ... -lcublas" only for --stressor-kind gemv):
//   SHA=$(sha256sum h100_verify_rev17w_r7.cu | cut -c1-16)
//   nvcc -O3 -arch=sm_90 -DNO_GREEN -DSRC_SHA=\"$SHA\" h100_verify_rev17w_r7.cu -o h100_verify_rev17w_r7
//
// Rev17w — NOT COMPILED LOCALLY (no nvcc on this machine). Base = h100_verify_rev17_w50build.cu
// (confirmed by git hash-object = 99ad9f5bc3ebc24d4b5f37515bbd2560b2b0053f, the exact blob that
// produced the W50 cluster data per README_W50_PROVENANCE.md). This is a LOGGING-ONLY patch:
// every new behavior is gated behind a new flag; with no new flags passed, output is intended
// to be byte-for-byte identical to the base file's behavior. See STEP D in the chat response for
// the SASS-diff verification this still needs before trusting that claim on real hardware.
// Cluster compile, with provenance baked in:
//   SHA=$(sha256sum h100_verify_rev17w.cu | cut -c1-16)
//   nvcc -O3 -arch=sm_90 -DNO_GREEN -DSRC_SHA=\"$SHA\" h100_verify_rev17w.cu -o h100_verify_rev17w
// h100_verify.cu  Rev 17w — GPU kernel-interference measurement harness (logging patch)
// Single translation unit.  Compile with:
//   nvcc -O2 -arch=sm_90 -lcuda -std=c++17 h100_verify.cu -o h100_verify
//
// Fixes applied vs Rev 7:
//  F1  Runtime 1-D ld.cg DCE probe  (small warmup chain; abort if median < 50 cyc)
//  F2  SASS comment: LDG variant is [SASS: verify post-compile], not asserted in source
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
#include <ctime>
#ifdef WITH_CUBLAS
#include <cublas_v2.h>   // r7: only for --stressor-kind gemv; the default build does not need it
#endif

#ifndef SRC_SHA
#define SRC_SHA "uncompiled-no-sha-passed"
#endif

// ─────────────────────────────────────────────────────────────────────────────
// rev17w additions: --outdir, --w50-only, --w50-log, --w50-repeat/--w50-realloc.
// DESIGN: every new global defaults to the value that reproduces base-file behavior exactly
// (g_outdir empty = cwd, same as the base file's bare filenames; g_w50_only/g_w50_log false;
// g_w50_repeat_n = 1, g_w50_realloc false = run the coarse sweep once, same as base).
// outpath() is the ONLY place a filename is touched for --outdir; every new or pre-existing
// fopen call for a results file goes through it so --outdir affects all of them uniformly.
// ─────────────────────────────────────────────────────────────────────────────
static std::string g_outdir;          // empty = unset (cwd, base-file behavior)
static bool         g_w50_only    = false;
static bool         g_w50_log     = false;
static int          g_w50_repeat_n = 1;      // 1 = run once (base-file behavior)
static bool         g_w50_realloc  = false;
static FILE*        g_points_tsv  = nullptr;  // D/points.tsv, opened once if --w50-log
static bool          g_stop_flag_device = false;  // --stop-flag-device: see stop_rig_stress() below
// rev17w round 6, STEP 3: --victim-hops N. Default 4096 matches both pre-existing hardcoded
// n_hops=4096 sites exactly, so the default path is unchanged.
static int           g_victim_hops = 4096;

// r7 additions. Every default reproduces r6; see the flag list in the file header.
static bool          g_chain_seed_set    = false;  // --chain-seed N: seeds ONLY the W50 victim chain
static unsigned      g_chain_seed        = 0;
static bool          g_stressor_seed_set = false;  // --stressor-seed M: seeds ONLY the per-point stressor chains
static unsigned      g_stressor_seed     = 0;
static bool          g_dup_first_level   = false;  // --dup-first-level
static bool          g_dup_skip_warm     = false;  // --dup-skip-warm: the regular first level skips its warm
static int           g_stamp_every       = 0;      // --stressor-stamp-every N; 0 = off
static int           g_flag_poll_every   = 0;      // --flag-poll-every N; 0 = off (k_stressor polls every round)
static bool          g_ts_atomics_off    = false;  // --ts-atomics-off
static long          g_flag_offset       = 0;      // --flag-offset BYTES (device stop flag only)
enum StressorKind { SK_CHASE = 0, SK_COPY, SK_GEMV, SK_FMA,
                    SK_CHASE_REAL, SK_NONE, SK_GEMV_BF16, SK_GEMM_BF16 };   // r7.3: last four
static StressorKind  g_stressor_kind     = SK_CHASE;  // --stressor-kind; chase = the r6 k_stressor path
static int           g_stressor_prelaunch    = 4;       // --stressor-prelaunch K
static int           g_stressor_max_launches = 100000;  // --stressor-max-launches
static int           g_victim_pad_mb     = 0;      // r7.2 --victim-pad-mb P; 0 = off
static void*         g_victim_pad        = nullptr;  // r7.2: the held pad, freed in r7_close()
static int           g_victim_xor_kb     = 0;      // r7.2 --victim-xor-kb K; 0 = off
static int           g_gemm_m            = 0;      // r7.3 --gemm-m M (gemm_bf16 only); 0 = unset
static const uint32_t kChaseRealRounds    = 64;     // r7.3 chase_real: k_stressor rounds per launch
static const int      kSmHistN            = 1024;   // r7.3 aggressor %smid histogram entries
static const int      kResidencyTimeoutMs = 2000;   // r7.3 victim residency handshake timeout
static const int      kQkvK = 4096, kQkvN = 6144;   // r7.3 Llama-3.1-8B QKV projection: K = hidden, N = q+k+v
static const size_t   kCublasWsBytes      = (size_t)32 << 20;   // r7.3 explicit cuBLAS workspace (bf16 kinds)
static double        g_r7_cov_min        = 2.0;    // r7.3 min coverage over real-path points (2 = no point yet)
static int           g_r7_resid_fails    = 0;      // r7.3 real-path points whose residency handshake timed out
static const uint32_t kStampCap           = 4096;   // stamp ring entries per block
static const uint32_t kFmaIters           = 10000;  // k_fma_loop dependent FFMAs per thread (~20 us, see k_fma_loop)
static const int      kStressorQueueDepth = 4;      // real-kernel launches kept queued ahead of the GPU
static bool r7_stressor_variant() { return g_stamp_every > 0 || g_flag_poll_every > 0 || g_ts_atomics_off; }
static const char* r7_kind_name(StressorKind k) {
    switch (k) { case SK_COPY: return "copy"; case SK_GEMV: return "gemv"; case SK_FMA: return "fma";
                 case SK_CHASE_REAL: return "chase_real"; case SK_NONE: return "none";              // r7.3
                 case SK_GEMV_BF16: return "gemv_bf16"; case SK_GEMM_BF16: return "gemm_bf16";       // r7.3
                 default: return "chase"; }
}

static std::string outpath(const char* fname) {
    if (g_outdir.empty()) return std::string(fname);
    return g_outdir + "/" + fname;
}

// mkdir wrapper: POSIX mkdir on Linux/cluster targets, _mkdir on Windows (dev-box compile check
// only — the actual runs are on the Linux cluster, where mkdir(path, 0755) is correct).
#ifdef _WIN32
#include <direct.h>
static int rev17w_mkdir(const char* path) { return _mkdir(path); }
#else
#include <sys/stat.h>
static int rev17w_mkdir(const char* path) { return mkdir(path, 0755); }
#endif

// --outdir D: refuse to start if D exists (caller's job to pick a fresh name, e.g. a timestamp);
// create it otherwise.  Called once from main(), before any output file is opened.
static void init_outdir(const std::string& d) {
    struct stat st{};
    if (stat(d.c_str(), &st) == 0) {
        fprintf(stderr, "ERROR: --outdir %s already exists; refusing to overwrite. "
                "Pick a fresh directory name.\n", d.c_str());
        exit(1);
    }
    if (rev17w_mkdir(d.c_str()) != 0) {
        perror(d.c_str());
        exit(1);
    }
    g_outdir = d;
}

// Wall-clock section timer, printed regardless of --w50-only (per the task's "print wall-clock
// seconds per top-level section regardless" instruction). Call section_t0() at the start of a
// top-level main() section and section_done("name", t0) right after it returns.
static std::chrono::high_resolution_clock::time_point section_t0() {
    return std::chrono::high_resolution_clock::now();
}
static void section_done(const char* name, std::chrono::high_resolution_clock::time_point t0) {
    double s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    printf("[TIMING] %-20s %.3f s\n", name, s);
}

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

// ── rev17w CPU/NUMA logging (host-side, for points.tsv) ─────────────────────
// Linux only -- the cluster target. sched_getcpu() is glibc; the cpu->node map is read from
// /sys/devices/system/node/node*/cpulist (no libnuma link dependency). move_pages is invoked
// via raw syscall (SYS_move_pages), also no extra link dependency. Every helper here returns
// -1 on any failure rather than aborting -- this is best-effort diagnostic logging, not a gate.
// FIX (round 5, E1): moved here from before fmt()'s own definition -- build_cpu_to_node_map()
// calls fmt(), so it must come after fmt() is declared. Moving the NUMA block, not fmt() itself,
// keeps the base file's §0 Utilities section (CK/CKL/fmt/Stat) in its original relative order.
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

// Built once, lazily: cpu index -> NUMA node, from /sys/devices/system/node/node*/cpulist.
static std::vector<int> g_cpu_to_node;
static void build_cpu_to_node_map() {
    if (!g_cpu_to_node.empty()) return;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    g_cpu_to_node.assign(ncpu > 0 ? (size_t)ncpu : 0, -1);
    for (int node = 0; node < 256; ++node) {
        std::string path = fmt("/sys/devices/system/node/node%d/cpulist", node);
        FILE* fp = fopen(path.c_str(), "r");
        if (!fp) { if (node > 0) break; else continue; }  // stop once node0 is also missing
        char line[4096] = {0};
        if (fgets(line, sizeof line, fp)) {
            char* tok = strtok(line, ",\n");
            while (tok) {
                int a, b;
                if (sscanf(tok, "%d-%d", &a, &b) == 2) {
                    for (int c = a; c <= b && c < (int)g_cpu_to_node.size(); ++c) g_cpu_to_node[c] = node;
                } else if (sscanf(tok, "%d", &a) == 1) {
                    if (a < (int)g_cpu_to_node.size()) g_cpu_to_node[a] = node;
                }
                tok = strtok(nullptr, ",\n");
            }
        }
        fclose(fp);
    }
}
static int numa_node_of_current_cpu(int& cpu_out) {
    cpu_out = sched_getcpu();
    if (cpu_out < 0) return -1;
    build_cpu_to_node_map();
    if ((size_t)cpu_out >= g_cpu_to_node.size()) return -1;
    return g_cpu_to_node[cpu_out];
}
// NUMA node of the page backing a host virtual address, via the move_pages(2) status-query
// form (nodes=NULL means "just report where it is", no actual move).
static int numa_node_of_address(void* addr) {
    void* pages[1] = { addr };
    int status[1] = { -1 };
    long rc = syscall(SYS_move_pages, 0 /*self*/, 1, pages, nullptr, status, 0);
    if (rc != 0) return -1;
    return status[0];
}
#else
static int numa_node_of_current_cpu(int& cpu_out) { cpu_out = -1; return -1; }
static int numa_node_of_address(void*) { return -1; }
#endif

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
    printf("  [%-4s] %-10s  %s%s%s\n",
           verdict_str[v], id, label, d.empty() ? "" : "  →  ", d.empty() ? "" : d.c_str());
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
    size_t persistingL2MaxBytes;  // read from prop at runtime; budget for persisting-window arms
    // Latency reference, measured per run (NOT literals).  l2_lat is set by ladder(), hbm_lat by
    // measure_hbm_latency(), or both are loaded from --cal-input under --no-ladder.
    // 0.0 = unset; S11.4b refuses to run on unset values.  (Zero-init via static Topo.)
    double l2_lat;    // cyc: p50 of the 1 MB ladder point (L2-resident)
    double hbm_lat;   // cyc: p50 of a cold 2xL2 chase (HBM-miss regime)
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
    // Read at runtime, never hardcoded.  The default persisting budget is smaller than the
    // victim (9.8 MB < 13.1 MB), so the S12 arms must raise it before any window is used.
    g_topo.persistingL2MaxBytes = (size_t)p.persistingL2CacheMaxSize;
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, g_topo.persistingL2MaxBytes));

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
// [SASS: verify post-compile]   cuobjdump -sass <binary> | grep 'LDG' | sort | uniq -c
// Record the actual instruction and count in the paper.  PTX ld.global.cg does not guarantee
// LDG.E.CG in SASS at sm_90; nvcc may emit LDG.E.STRONG.GPU or LDG.E.SYS.  [F2]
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
    // rev17w: host copy of the chain, populated only when chase_fill's keep_host=true. Empty
    // (default-constructed) for every existing call site, so this adds no behavior change.
    std::vector<uint32_t> h_chain;
};

// Knuth-shuffle single-cycle permutation, verified on host, then uploaded.
// rev17w: keep_host=true additionally copies the host chain into ca.h_chain (for
// victim_path.u32 under --w50-log). Default false reproduces the base file's ChaseArr exactly
// (h_chain stays empty, no extra host memory retained, no extra copy).
static ChaseArr chase_fill(size_t n_elems, bool keep_host = false) {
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
    if (keep_host) ca.h_chain = chain;  // rev17w: only when the caller asked for it
    return ca;
}

// rev17w: write the host-side replica of the probe's visited sequence (idx=0, then idx=chain[idx]
// repeated) to <outpath>/victim_path.u32, as raw uint32_t indices, little-endian native.  This is
// the EXACT walk k_concurrent_hops performs (one ldcg = one chain[] step; see k_concurrent_hops'
// definition), computed on the host so no device change is needed.  Index h of this file is the
// value of idx BEFORE hop h's load issues -- i.e. the address k_concurrent_hops dereferenced to
// produce lat_out[h] -- not the value after.  See STEP D in the chat response for why this
// ordering is INFERRED FROM SOURCE, not SASS-verified: it has not been checked against cuobjdump.
static void write_victim_path(const ChaseArr& victim, uint32_t n_steps, const char* fname) {
    if (victim.h_chain.empty()) {
        fprintf(stderr, "write_victim_path: ChaseArr has no host chain (chase_fill keep_host=false); skipping\n");
        return;
    }
    std::vector<uint32_t> path(n_steps);
    uint32_t idx = 0;
    for (uint32_t h = 0; h < n_steps; ++h) {
        path[h] = idx;                              // address used for hop h, BEFORE the step
        idx = victim.h_chain[idx % victim.h_chain.size()];
    }
    std::string full = outpath(fname);
    FILE* fp = fopen(full.c_str(), "wb");
    if (!fp) { perror(full.c_str()); return; }
    fwrite(path.data(), sizeof(uint32_t), path.size(), fp);
    fclose(fp);
}

// r7 B1: chase_fill from a private glibc rand() state, so a seed changes only this one buffer.
// rand() is never seeded in r6, and the W50 victim is NOT the first rand() consumer (the DCE probe,
// 60-point ladder, HBM-latency chain, ambient rig, partition probe and 4 rho rigs come first,
// ~6.7e8 calls at V=20 MiB), so srand() before the victim build cannot reproduce r6's chain.
// Instead: switch rand() to a private TYPE_3 state (initstate with 128 B = the same generator
// srand() drives), build, switch back, then advance the global state by the n-1 calls chase_fill
// makes, so every later rand() consumer sees exactly r6's sequence. pr keeps its position, so a
// second build (--w50-realloc) continues the private stream instead of repeating the chain.
// Checked offline against glibc 2.35: private build == srand(N) build; next global fill == r6's.
struct PrivRng { int32_t state[32] = {}; bool init = false; };   // 128 B -> glibc TYPE_3 (r7.2: state{} -> constant init)
static PrivRng g_victim_rng, g_stressor_rng;
static ChaseArr chase_fill_private(size_t n_elems, bool keep_host, PrivRng& pr, unsigned seed) {
#ifdef __linux__
    char* prev = pr.init ? setstate((char*)pr.state) : initstate(seed, (char*)pr.state, sizeof pr.state);
    pr.init = true;
    ChaseArr ca = chase_fill(n_elems, keep_host);
    setstate(prev);
    for (size_t i = n_elems - 1; i > 0; --i) (void)rand();
    return ca;
#else
#error "chase_fill_private requires glibc initstate/setstate"   // r7.2: never fall back to srand() on the global stream
#endif
}

// r7.2 1B --victim-xor-kb K: rewrite the W50 victim chain IN PLACE (same allocation, same base address,
// no rand() draws) so logical element L lives at physical f(L) and every stored next pointer is f(next).
// f(L) = L ^ m with m = K KiB in elements, except f(0) = 0 and f(m) = m: every walk kernel hard-codes
// idx = 0 (k_concurrent_hops, k_victim, k_partition_hops, k_fused_warm_chase) and may not change, so
// logical 0 must stay at physical 0; fixing m too keeps f a bijection. The walk therefore visits the
// same logical sequence, and every timed hop h >= 1 whose logical index is not m has its address bit
// log2(K*1024) flipped with no carries (on the default V = 20 chain, logical m is never visited in
// hops 1..4095 for any K in 4..1024). keep_host: the physical chain replaces h_chain (victim_path.u32
// records physical indices) and the logical one is kept for victim_path_logical.u32.
static std::vector<uint32_t> g_victim_logical_chain;
static void victim_xor_remap(ChaseArr& ca, bool keep_host) {
    const uint32_t m = (uint32_t)g_victim_xor_kb * 1024u / sizeof(uint32_t);
    if ((size_t)2 * m > ca.n || ca.n % ((size_t)2 * m) != 0) {
        fprintf(stderr, "ERROR: --victim-xor-kb %d needs the victim (%zu elems) to be a multiple of 2*%u elems\n",
                g_victim_xor_kb, ca.n, m);
        exit(1);
    }
    std::vector<uint32_t> logical = ca.h_chain;
    if (logical.empty()) {
        logical.resize(ca.n);
        CK(cudaMemcpy(logical.data(), ca.d, ca.n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    auto f = [m](uint32_t L) -> uint32_t { return (L == 0u || L == m) ? L : (L ^ m); };
    std::vector<uint32_t> phys(ca.n);
    for (size_t L = 0; L < ca.n; ++L) phys[f((uint32_t)L)] = f(logical[L]);
    CK(cudaMemcpy(ca.d, phys.data(), ca.n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    if (keep_host) { ca.h_chain = phys; g_victim_logical_chain = logical; }
    printf("victim_xor: m=%u elems (bit %d of the byte address) applied at %p\n",
           m, (int)std::log2((double)g_victim_xor_kb * 1024.0), (void*)ca.d);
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
                    "verify with: cuobjdump -sass <binary> | grep 'LDG' | sort | uniq -c  [SASS: verify post-compile]",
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

    printf("[WARM]  400 ms SM ramp complete\n");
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
    printf("[CLK]  SM clock = %.3f GHz  (expected 1.980 GHz on H100 SXM)\n", g_ghz);
    cal_f64("clock_ghz", g_ghz);
    cal_write(false);
}

// --- Clock sampling ---
// The SM clock is measured, not read.  A single %clock read is a 32-bit counter with an arbitrary
// origin, so the ratio of two such reads is not a clock ratio.  Instead, k_clock_probe times a fixed
// clock64 span against host wall time.  Returns Hz.  Name kept from the spec; the return is Hz.
static double host_read_sm_clock() {
    uint64_t* d_out;
    CK(cudaMalloc(&d_out, 2 * sizeof(uint64_t)));
    auto w0 = std::chrono::high_resolution_clock::now();
    k_clock_probe<<<1, 32>>>(d_out, 1u << 22);
    CK(cudaDeviceSynchronize());
    auto w1 = std::chrono::high_resolution_clock::now();
    uint64_t h[2];
    CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d_out);
    double s = std::chrono::duration<double>(w1 - w0).count();
    return (double)h[0] / s;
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

// DESIGN: flush buffer allocated once at startup (init_flush_buf), never freed between calls.
// Correctness: buffer is non-persisting (ld.cg / st.cs), so cudaCtxResetPersistingL2Cache()
// doesn't apply to it. Residual L2 warmth from flush is overwritten by k_warm's ld.ca pass
// before any timing measurement begins. Allocating per-call caused 300-400ms spikes per
// NVIDIA DevForum #281839 (deferred scrubbing on large cudaFree).
// Rejected alternatives: cudaMemPoolSetAttribute release threshold (changes global allocator
// state that measurements depend on); cudaMallocAsync/cudaFreeAsync (moves the cost, does not
// remove the scrubbing spike).
static uint32_t* g_flush_buf  = nullptr;
static uint32_t* g_flush_sink = nullptr;

static void init_flush_buf() {
    CK(cudaMalloc(&g_flush_buf,  g_topo.flush_elems * sizeof(uint32_t)));
    CK(cudaMalloc(&g_flush_sink, sizeof(uint32_t)));
    CK(cudaMemset(g_flush_buf, 0, g_topo.flush_elems * sizeof(uint32_t)));
}

static void free_flush_buf() {
    CK(cudaFree(g_flush_buf));
    CK(cudaFree(g_flush_sink));
    g_flush_buf = nullptr;
    g_flush_sink = nullptr;
}

static void l2_flush() {
    // General eviction via capacity pressure
    int threads = 256;
    int blocks  = std::min((int)((g_topo.flush_elems + threads - 1) / threads),
                           g_topo.sm_count * 4);
    k_flush<<<blocks, threads>>>(g_flush_buf, (uint32_t)g_topo.flush_elems, g_flush_sink);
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

// --victim-mb <MB> override.  -1 = no override.  Set in main() after topology(); read by ladder()
// (suppresses S3.3 recalibration of victim_elems).  make_rig() and null_rig both use
// g_topo.victim_elems, so the override propagates to the victim, the null control, and the
// partition probe.
static double g_victim_mb_override = -1.0;
static bool   g_pressure_sweep     = false;   // --pressure-sweep: run section 11.4c (prereg_2_1b)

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

    printf("[LADDER]  %-4s  %-8s  %-6s  %-7s  %-7s  %-7s\n", "MB", "frac", "n", "p50", "p95", "p99");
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
        printf("[LADDER]  %-4d  %-8.2f  %-6zu  %-7.0f  %-7.0f  %-7.0f\n",
               fi + 1, pts.back().fraction, n, st.p50, st.p95, st.p99);
    }

    cudaFree(d_lat); cudaFree(d_sink); cudaFree(d_round);

    // L2-hit latency for this run: p50 of the 1 MB point, fully L2-resident and below the cliff.
    // NOT pts.back(): the largest point (1.14xL2) keeps its p50 at L2 latency (see S3.2 comment).
    g_topo.l2_lat = pts.front().p50_cyc;

    // S3.1: p50 plateau.  The rev10 "tier counter" counted every flat step as a tier, so a
    // flat ladder passed.  Replaced by a plain plateau check on p50.
    double p50_max = 0, p50_min = 1e30;
    for (const auto& p : pts) { p50_max = std::max(p50_max, p.p50_cyc); p50_min = std::min(p50_min, p.p50_cyc); }
    push_verdict("S3.1", "Ladder p50 plateau", (p50_max / p50_min < 1.10) ? PASS : WARN,
        fmt("p50 max/min = %.2f over all sizes", p50_max / p50_min));

    // S3.2 uses p99, not p50. At 1.14×L2 only ~13% of hops miss L2, so the median stays at
    // L2 latency and the tail moves first. The cliff appears in p99 before p50 because partial
    // cache fits are common in set-associative caches (8-16 way on H100).
    double p99_base = pts.front().p99_cyc;
    double p99_max  = 0;
    for (const auto& p : pts) p99_max = std::max(p99_max, p.p99_cyc);
    g_ladder_flat = (p99_max / p99_base < 1.5);
    if (g_ladder_flat)
        push_verdict("S3.2", "Ladder p99 range", WARN,
            fmt("p99 max/base = %.2f < 1.5 — tail never leaves L2 tier", p99_max / p99_base));
    else
        push_verdict("S3.2", "Ladder p99 range", PASS, fmt("p99 max/base = %.2f", p99_max / p99_base));

    // S3.3: cliff = start of the trailing run where every larger size has p99 > 1.3x baseline.
    // Requiring the run to be sustained rejects single-size spikes (e.g. 2 MB here, p99 760).
    // Forward scan: first index i such that every point from i to the end exceeds 1.3x.
    int cliff = -1;
    for (int i = 0; i < (int)pts.size() && cliff < 0; ++i) {
        bool sustained = true;
        for (int j = i; j < (int)pts.size(); ++j)
            if (pts[j].p99_cyc <= 1.3 * p99_base) { sustained = false; break; }
        if (sustained) cliff = i;
    }
    if (cliff >= 0) {
        double cliff_MB = (double)pts[cliff].elems * sizeof(uint32_t) / (1 << 20);
        push_verdict("S3.3", "Ladder cliff", PASS,
            fmt("sustained p99 > 1.3x baseline from %.0f MB", cliff_MB));
        // victim_elems = 0.5 x cliff, so the victim sits inside the region that still fits L2.
        // With --victim-mb active the cliff is still reported, but victim_elems is NOT overwritten:
        // the override is the victim under test, not the ladder's suggestion.
        if (g_victim_mb_override < 0) {
            size_t ve = (size_t)(0.5 * (double)pts[cliff].elems) & ~(size_t)7;
            g_topo.victim_elems = ve;
            printf("victim_elems recalibrated to %zu (%.1f MB) = 0.5 x cliff\n",
                   ve, (double)ve * sizeof(uint32_t) / (1 << 20));
        } else {
            printf("ladder cliff %.1f MB reported; victim_elems kept at --victim-mb override (%.2f MB)\n",
                   cliff_MB, g_victim_mb_override);
        }
        cal_f64("ladder_cliff_mb", cliff_MB);
    } else {
        push_verdict("S3.3", "Ladder cliff", WARN,
            "no sustained p99 cliff detected, victim_elems uncalibrated (kept 0.25 x L2)");
    }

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
// Partition-probe centroids (ascending), copied out for the evict_curve.csv header.
static std::vector<double> g_part_centroids;

// Per-hop samples from one dependent chase (one hop per sample, not averaged), so a
// bimodal near/far split is not washed out by averaging.
__global__ void k_partition_hops(const uint32_t* __restrict__ arr, uint32_t n, uint32_t hops,
                                 uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) {
        uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx % n);
        uint64_t t1 = clk_dep(idx);
        lat_out[h] = (uint32_t)(t1 - t0);
    }
    *sink = idx;
}

// DESIGN: the probe runs on WARM data by design.  rev10's cold probe gave hi_fraction=0.998
// because every hop went to HBM, which says nothing about partition structure.  The near/far
// L2 split is only visible once the array is resident.  Per-hop samples are split with
// 1-D k-means (k=2), per the arXiv 2501.12084 methodology.
// Rejected: reusing the victim warm from run_warm() (couples this probe to call order);
// reading "no partition" from cold data (type-II error, see above).
static void partition_probe() {
    size_t n = g_topo.victim_elems;
    ChaseArr ca = chase_fill(n);
    l2_flush();

    static uint32_t* d_warmup_sink = nullptr;
    if (!d_warmup_sink) CK(cudaMalloc(&d_warmup_sink, sizeof(uint32_t)));
    int wt = 256;
    int wb = std::min((int)((n / 8 + wt - 1) / wt), g_topo.sm_count * 4);
    k_warm<<<wb, wt>>>(ca.d, n, d_warmup_sink);
    CK(cudaDeviceSynchronize());

    const uint32_t hops = 4096;
    uint32_t* d_lat;
    uint32_t* d_sink;
    CK(cudaMalloc(&d_lat,  hops * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    k_partition_hops<<<1, 32>>>(ca.d, (uint32_t)n, hops, d_lat, d_sink);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(hops);
    CK(cudaMemcpy(h.data(), d_lat, hops * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_lat); cudaFree(d_sink); cudaFree(ca.d);

    /* DIAGNOSTIC_START */
    // TEMPORARY: chooses k from the latency histogram.  Remove after one confirmed cluster run.
    // k_auto is defined inside this block and used below.  When the block is removed, replace
    // k_auto with the confirmed constant k.
    std::vector<uint32_t> sorted_d(h);
    std::sort(sorted_d.begin(), sorted_d.end());
    const int DIAG_LO = 200, DIAG_HI = 900, DIAG_BIN = 20;
    const int n_bins = (DIAG_HI - DIAG_LO) / DIAG_BIN;
    std::vector<size_t> hist(n_bins, 0);
    for (uint32_t v : sorted_d) {
        if ((int)v < DIAG_LO || (int)v >= DIAG_HI) continue;
        hist[((int)v - DIAG_LO) / DIAG_BIN]++;
    }
    // 3-bin moving average; at the ends only the bins that exist are averaged.
    std::vector<double> smooth(n_bins, 0.0);
    for (int b = 0; b < n_bins; ++b) {
        double s = 0; int m = 0;
        for (int d = -1; d <= 1; ++d) {
            int q = b + d;
            if (q >= 0 && q < n_bins) { s += (double)hist[q]; ++m; }
        }
        smooth[b] = s / m;
    }
    // Peak: strictly greater than both neighbours and greater than 5% of all samples.
    const double peak_min = 0.05 * (double)h.size();
    int n_peaks = 0;
    for (int b = 0; b < n_bins; ++b) {
        double left  = (b > 0)          ? smooth[b - 1] : -1.0;
        double right = (b < n_bins - 1) ? smooth[b + 1] : -1.0;
        if (smooth[b] > left && smooth[b] > right && smooth[b] > peak_min) ++n_peaks;
    }
    for (int b = 0; b < n_bins; ++b)
        if (hist[b] > 0)
            fprintf(stderr, "partition_probe DIAGNOSTIC: bin [%d-%d cyc] count=%zu\n",
                    DIAG_LO + b * DIAG_BIN, DIAG_LO + (b + 1) * DIAG_BIN, hist[b]);
    if (n_peaks < 2)
        fprintf(stderr, "partition_probe DIAGNOSTIC: fewer than 2 peaks found, defaulting k=2\n");
    int k_auto = std::min(6, std::max(2, n_peaks));
    fprintf(stderr, "partition_probe DIAGNOSTIC: detected %d peaks, using k=%d\n", n_peaks, k_auto);
    /* DIAGNOSTIC_END */

    // 1-D k-means with k = k_auto.  Initial centroids at evenly spaced percentiles (i+1)/(k+1) of the
    // sorted per-hop sample, so the starting point is data-driven.
    std::vector<uint32_t> sorted_h(h);
    std::sort(sorted_h.begin(), sorted_h.end());
    std::vector<float> c(k_auto);
    for (int i = 0; i < k_auto; ++i) {
        double p = (double)(i + 1) / (k_auto + 1);
        c[i] = (float)sorted_h[(size_t)(p * (hops - 1))];
    }

    auto nearest = [&](uint32_t v) {
        int best = 0;
        float bd = std::fabs((float)v - c[0]);
        for (int k = 1; k < k_auto; ++k) {
            float d = std::fabs((float)v - c[k]);
            if (d < bd) { bd = d; best = k; }
        }
        return best;
    };

    for (int iter = 0; iter < 100; ++iter) {
        std::vector<double> sum(k_auto, 0.0);
        std::vector<size_t> n_k(k_auto, 0);
        for (uint32_t v : h) {
            int b = nearest(v);
            sum[b] += v; ++n_k[b];
        }
        bool empty = false;
        for (int k = 0; k < k_auto; ++k) if (n_k[k] == 0) empty = true;
        if (empty) {
            fprintf(stderr, "partition_probe WARN: empty cluster at iteration %d, k=%d\n", iter, k_auto);
            break;
        }
        bool converged = true;
        for (int k = 0; k < k_auto; ++k) {
            float nc = (float)(sum[k] / n_k[k]);
            if (std::fabs(nc - c[k]) >= 1e-3f) converged = false;
            c[k] = nc;
        }
        if (converged) break;
    }

    // Final populations, then sort centroids ascending with their populations.
    std::vector<size_t> cnt(k_auto, 0);
    for (uint32_t v : h) ++cnt[nearest(v)];
    std::vector<int> order(k_auto);
    for (int k = 0; k < k_auto; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return c[a] < c[b]; });
    std::vector<float>  c_sorted(k_auto);
    std::vector<size_t> cnt_sorted(k_auto);
    for (int k = 0; k < k_auto; ++k) { c_sorted[k] = c[order[k]]; cnt_sorted[k] = cnt[order[k]]; }
    c = c_sorted;
    cnt = cnt_sorted;
    g_part_centroids.assign(c.begin(), c.end());

    // Degeneracy: adjacent centroids at or below 20 cyc apart.  WARN and continue, do not abort.
    bool degenerate = false;
    for (int k = 0; k + 1 < k_auto; ++k) {
        float gap_k = c[k + 1] - c[k];
        if (gap_k <= 20.0f) {
            degenerate = true;
            fprintf(stderr, "partition_probe k=%d degenerate: centroids collapsed at positions %d/%d (%.1f vs %.1f cyc)\n",
                    k_auto, k, k + 1, c[k], c[k + 1]);
        }
    }

    // Bimodal boundary: the largest gap between adjacent centroids, if it exceeds 50 cyc.
    std::vector<double> frac(k_auto);
    for (int k = 0; k < k_auto; ++k) frac[k] = (double)cnt[k] / hops;
    int    best_gap_idx = 0;
    double best_gap     = -1.0;
    for (int k = 0; k + 1 < k_auto; ++k) {
        double g = (double)c[k + 1] - (double)c[k];
        if (g > best_gap) { best_gap = g; best_gap_idx = k; }
    }
    double fraction_above = 0.0;
    for (int k = best_gap_idx + 1; k < k_auto; ++k) fraction_above += frac[k];
    g_part.bimodal     = (best_gap > 50.0);
    g_part.hi_fraction = fraction_above;
    g_part.lo_p50      = c[best_gap_idx];
    g_part.hi_p50      = c[best_gap_idx + 1];

    std::string cent_s, frac_s;
    for (int k = 0; k < k_auto; ++k) {
        cent_s += fmt("%s%.0f", k ? " " : "", c[k]);
        frac_s += fmt("%s%.3f", k ? " " : "", frac[k]);
    }
    printf("[PART]  k=%d  bimodal=%s  largest_gap=%.0f cyc  boundary=%d/%d\n",
           k_auto, g_part.bimodal ? "yes" : "no", best_gap, best_gap_idx, best_gap_idx + 1);
    printf("[PART]  centroids=[%s] cyc  fractions=[%s]%s\n",
           cent_s.c_str(), frac_s.c_str(), degenerate ? "  DEGENERATE" : "");
    printf("[PART]  near=%.1f  far=%.1f  gap=%.1f  thr_nominal=%.1f  far %s thr\n",
           c[0], c[k_auto - 1], c[k_auto - 1] - c[0], (g_topo.l2_lat + g_topo.hbm_lat) / 2.0,
           c[k_auto - 1] > (g_topo.l2_lat + g_topo.hbm_lat) / 2.0 ? "ABOVE" : "BELOW");

    cal_bool("partition_bimodal",   g_part.bimodal);
    cal_f64 ("partition_hi_frac",   g_part.hi_fraction);
    cal_i64 ("partition_k",         k_auto);
    for (int k = 0; k < k_auto; ++k) {
        cal_f64(fmt("partition_c%d", k).c_str(), c[k]);
        cal_f64(fmt("partition_f%d", k).c_str(), frac[k]);
    }

    push_verdict("S4.k", "Adaptive k-means partition", degenerate ? WARN : PASS,
        fmt("k=%d  centroids=[%s] cyc  fractions=[%s]  largest gap %.0f cyc (%s 50 cyc)",
            k_auto, cent_s.c_str(), frac_s.c_str(), best_gap,
            best_gap > 50.0 ? "exceeds" : "does not exceed"));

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

    printf("[BW]  %.1f GB/s  (4xL2 = %.0f MB streaming, ld.cs evict-first)\n",
           g_bw_gbps, g_topo.bw_elems * 4.0 / 1048576.0);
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

    printf("[OCC]  %d / %d SMs active (lower bound from k_census)\n", g_active_sms, nsm);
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
    CUgreenCtx  ga, gb;     // two disjoint-SM green contexts
    CUstream    sa, sb;     // one stream in each partition
    int         sm_count;   // SMs per partition
};
static GreenCtx g_green{};
#endif
static bool g_green_ok = false;

#ifndef NO_GREEN
// Destroys both green contexts and their streams.  Called from main() before free_flush_buf().
static void free_green() {
    if (!g_green_ok) return;
    CKL(cuStreamDestroy(g_green.sa));
    CKL(cuStreamDestroy(g_green.sb));
    CKL(cuGreenCtxDestroy(g_green.ga));
    CKL(cuGreenCtxDestroy(g_green.gb));
    g_green_ok = false;
}

static void green_section() {
    CK(cudaDeviceSynchronize());
    CUdevice dev; CKL(cuCtxGetDevice(&dev));

    // Hopper: minCount ≥ 8, multiples of 8.
    // NB: green contexts provide SM isolation but NOT L2 isolation —
    //     cross-partition L2 interference is still measured correctly by this harness.
    int target = (g_topo.sm_count / 2) & ~7;
    if (target < 8) { push_verdict("S9.1", "Green ctx", SKIP, "too few SMs"); return; }

    CUdevResource full{};
    CKL(cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM));

    // Probe: split the device into two disjoint groups of t SMs; step down by 8 on failure.
    CUdevResource groups[2];
    CUdevResource remaining{};
    int chosen = 0;
    for (int t = target; t >= 8 && chosen == 0; t -= 8) {
        unsigned int n_groups = 2;
        CUresult r = cuDevSmResourceSplitByCount(groups, &n_groups, &full, &remaining, 0, (unsigned int)t);
        if (r == CUDA_SUCCESS && n_groups >= 2) chosen = t;
    }
    if (chosen == 0) {
        push_verdict("S9.1", "Green ctx", WARN, "cuDevSmResourceSplitByCount failed for 2 disjoint groups");
        cal_bool("green_ctx_ok", false);
        cal_write(false);
        return;
    }

    CUdevResourceDesc desc_a{}, desc_b{};
    CKL(cuDevResourceGenerateDesc(&desc_a, &groups[0], 1));
    CKL(cuDevResourceGenerateDesc(&desc_b, &groups[1], 1));
    CKL(cuGreenCtxCreate(&g_green.ga, desc_a, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CKL(cuGreenCtxCreate(&g_green.gb, desc_b, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CKL(cuGreenCtxStreamCreate(&g_green.sa, g_green.ga, CU_STREAM_NON_BLOCKING, 0));
    CKL(cuGreenCtxStreamCreate(&g_green.sb, g_green.gb, CU_STREAM_NON_BLOCKING, 0));
    g_green.sm_count = chosen;
    g_green_ok = true;

    push_verdict("S9.1", "Green ctx", PASS, fmt("two disjoint partitions of %d SMs each", chosen));
    cal_bool("green_ctx_ok",   true);
    cal_i64 ("green_sm_count", chosen);
    cal_write(false);
}
#else
// Compiled out: green contexts are not measured in this build (-DNO_GREEN).
// S11.5, Elvinger Fig3 and S12_EXT reference g_green.sa/sb/sm_count outside any #ifndef.
// Those paths are gated by g_green_ok, which is false in this build, so a null stub with the
// same fields lets them compile and skip.
struct GreenCtx { cudaStream_t sa, sb; int sm_count; };
static GreenCtx g_green{};
static void free_green() {}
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

// rev17w: smid_out/rounds_out default nullptr; every existing call site compiles and behaves
// exactly as before. Both are written strictly AFTER the round loop exits (never inside it),
// per the task's explicit constraint. The round loop itself (from "for (uint32_t r..." to the
// closing brace right before stcs) is BYTE-FOR-BYTE UNCHANGED.
__global__ void k_stressor(const uint32_t* __restrict__ arr,
                            uint32_t n, uint32_t rounds,
                            volatile uint32_t* stop_flag,
                            unsigned long long* __restrict__ ts_out,   // [0]=min_start [1]=max_stop
                            uint32_t* __restrict__ sink,
                            volatile uint32_t* go_flag,                // host sets 1 to release
                            uint32_t* __restrict__ smid_out = nullptr,          // [blockIdx.x], thread 0 only
                            unsigned long long* __restrict__ rounds_out = nullptr,  // one atomicAdd per thread, after the loop
                            unsigned long long* __restrict__ rounds_per_block_out = nullptr) {  // [blockIdx.x], thread 0's own r, after the loop
    // Ready gate: thread 0 polls the host-set flag (one bus poll per block), then
    // the whole block is released together.
    if (threadIdx.x == 0)
        while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)((uint64_t)tid * 7919u % n);

    // ---- UNCHANGED FROM BASE FILE: do not edit this loop ----
    uint32_t r;
    for (r = 0; r < rounds; ++r) {
        if (*stop_flag) break;

        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        atomicMin(ts_out + 0, gt0);

        idx = hop8(arr, idx % n);

        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        atomicMax(ts_out + 1, gt1);
    }
    // ---- end unchanged region ----
    // r == number of fully completed rounds at exit, whether by the loop condition or by the
    // stop_flag break (a broken-out round was not counted, since ++r only runs on normal
    // continuation in a for-loop -- confirmed from the for-statement semantics, not assumed).
    if (rounds_out) atomicAdd(rounds_out, (unsigned long long)r);
    if (smid_out && threadIdx.x == 0) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
    }
    // rev17w round 6: thread 0's own r is this block's round count. Threads in the same block
    // share the same stop_flag read timing closely enough that thread 0's value is a fair
    // per-block representative; this is a NEW round, not a repeat of rounds_out (the grand
    // total across every thread) -- rounds_total vs rounds-per-block-min/median/max are two
    // different, both-requested, quantities.
    if (rounds_per_block_out && threadIdx.x == 0) rounds_per_block_out[blockIdx.x] = (unsigned long long)r;
    stcs(sink + tid, idx);
}

// r7 B3/B4: k_stressor_x is a COPY of k_stressor, selected on the host only when a variant flag is
// given, so k_stressor's own SASS is untouched. Each template flag adds or removes exactly:
//   POLL_EVERY: the stop-flag load runs only on rounds r % poll_every == 0 (a countdown, so no
//               division per round). poll_every = 1 polls every round, like k_stressor.
//   TS_OFF:     the two contended atomicMin/atomicMax timestamp REDs are removed. Each thread keeps
//               its first round-start and last round-stop globaltimer in registers and stores them
//               once after the loop (thr_ts[2*tid], thr_ts[2*tid+1]). The host min/max over threads
//               equals what the atomics computed: globaltimer is monotonic per thread, and a thread
//               that ran 0 rounds leaves ~0 / 0 (neutral for min / max), as it issued no atomics.
//   STAMP:      thread 0 of each block writes (r, gt1) every stamp_every rounds, starting at r = 0,
//               into its block's ring stamps[2*(blockIdx.x*stamp_cap + k % stamp_cap)], and stores
//               its stamp count after the loop (count > stamp_cap = the ring wrapped). gt1 is the
//               round's own end-of-round %globaltimer read, so stamping adds no timer read.
// Everything else (gate, start index, hop8, the post-loop smid/rounds/sink writes) is k_stressor's.
template <bool STAMP, bool POLL_EVERY, bool TS_OFF>
__global__ void k_stressor_x(const uint32_t* __restrict__ arr,
                             uint32_t n, uint32_t rounds,
                             volatile uint32_t* stop_flag,
                             unsigned long long* __restrict__ ts_out,
                             uint32_t* __restrict__ sink,
                             volatile uint32_t* go_flag,
                             uint32_t* __restrict__ smid_out,
                             unsigned long long* __restrict__ rounds_out,
                             unsigned long long* __restrict__ rounds_per_block_out,
                             uint32_t poll_every,
                             uint32_t stamp_every, uint32_t stamp_cap,
                             unsigned long long* __restrict__ stamps,
                             uint32_t* __restrict__ stamp_count,
                             unsigned long long* __restrict__ thr_ts) {
    if (threadIdx.x == 0)
        while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = (uint32_t)((uint64_t)tid * 7919u % n);
    uint32_t poll_cd = 1, stamp_cd = 1, n_stamps = 0;
    unsigned long long ts_first = ~0ull, ts_last = 0ull;

    uint32_t r;
    for (r = 0; r < rounds; ++r) {
        if (POLL_EVERY) {
            if (--poll_cd == 0) { poll_cd = poll_every; if (*stop_flag) break; }
        } else {
            if (*stop_flag) break;
        }

        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        if (TS_OFF) { if (r == 0) ts_first = gt0; }
        else        atomicMin(ts_out + 0, gt0);

        idx = hop8(arr, idx % n);

        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        if (TS_OFF) ts_last = gt1;
        else        atomicMax(ts_out + 1, gt1);

        if (STAMP && threadIdx.x == 0 && --stamp_cd == 0) {
            stamp_cd = stamp_every;
            size_t slot = (size_t)blockIdx.x * stamp_cap + (n_stamps % stamp_cap);
            stamps[2 * slot + 0] = (unsigned long long)r;
            stamps[2 * slot + 1] = gt1;
            ++n_stamps;
        }
    }
    if (rounds_out) atomicAdd(rounds_out, (unsigned long long)r);
    if (smid_out && threadIdx.x == 0) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
    }
    if (rounds_per_block_out && threadIdx.x == 0) rounds_per_block_out[blockIdx.x] = (unsigned long long)r;
    if (TS_OFF) { thr_ts[2 * tid + 0] = ts_first; thr_ts[2 * tid + 1] = ts_last; }
    if (STAMP && threadIdx.x == 0) stamp_count[blockIdx.x] = n_stamps;
    stcs(sink + tid, idx);
}

// r7 B5 marker: one %globaltimer read stored to out[slot] (slot 2*i = launch i begin, 2*i+1 = end).
__global__ void k_gt_marker(unsigned long long* __restrict__ out, uint32_t slot) {
    unsigned long long gt;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt));
    out[slot] = gt;
}

// r7 B5 copy co-runner (Elvinger-style): out[i] = in[i] over n4 float4s, grid-stride. in and out
// are S/2 each, so one launch reads S/2 and writes S/2 bytes. Unlike k_elvinger_copy_vec above it
// has no stop flag and no inner repeat loop: one launch = one pass, relaunched by the host.
// r7.3: sm_hist (nullable) counts, per %smid, the blocks of every launch (thread 0 of each block, one atomic).
__global__ void k_copy_f4(const float4* __restrict__ in, float4* __restrict__ out, size_t n4,
                          unsigned int* __restrict__ sm_hist) {
    if (sm_hist && threadIdx.x == 0) {
        unsigned int smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid < (unsigned)kSmHistN) atomicAdd(&sm_hist[smid], 1u);
    }
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
        out[i] = in[i];
}

// r7 B5 compute-bound negative control: iters dependent FFMAs per thread, all in registers, then
// one store per thread so the chain cannot be deleted. One warp per SMSP at 66 x 128, so the chain
// is latency-bound (~4 cyc/FFMA): kFmaIters = 10000 -> ~40k cyc ~ 20 us at 1.98 GHz, about one
// copy launch at mid S (estimate, not measured; stressor_launches.tsv gives the real duration).
__global__ void k_fma_loop(float* __restrict__ out, uint32_t iters, unsigned int* __restrict__ sm_hist) {
    if (sm_hist && threadIdx.x == 0) {   // r7.3: same %smid census as k_copy_f4
        unsigned int smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (smid < (unsigned)kSmHistN) atomicAdd(&sm_hist[smid], 1u);
    }
    float a = (float)threadIdx.x * 1e-3f;
    const float b = 0.999999f, c = 1e-7f;
#pragma unroll 8
    for (uint32_t i = 0; i < iters; ++i) a = fmaf(a, b, c);
    out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}

// Section 11.4c preconditioning kernel (prereg_2_1b).  Finite: two streaming passes over the buffer,
// then it returns.  ld.global.cs (evict-first) is deliberate: pressure must displace victim lines,
// not pin in L2.  The caller synchronises on its own stream only, never cudaDeviceSynchronize.
__global__ void k_pressure(const uint32_t* __restrict__ arr, uint32_t n,
                           uint32_t* __restrict__ sink) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (uint32_t i = tid; i < n; i += stride) {                      // pass 1
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(arr + i) : "memory");
        acc ^= v;
    }
    for (uint32_t i = tid + n / 2; i < n + n / 2; i += stride) {      // pass 2, offset by half
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(arr + (i % n)) : "memory");
        acc ^= v;
    }
    if (acc == 0xdeadbeef) stcs(sink, acc);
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

// rev17w: keep_host_victim defaults to false, so every pre-existing make_rig() call site is
// unchanged. rho_confirm() passes g_w50_log for warm_rig specifically, since victim_path.u32
// (write_victim_path) needs ChaseArr.h_chain populated -- it is the only consumer.
static Rig make_rig(bool keep_host_victim = false, bool w50_victim = false) {   // r7: w50_victim (B1)
    // Footprint fix (Rev17): n_rounds must scale with victim_elems.
    // k_victim does 8 hops per round. One full traversal = victim_elems / 8 rounds.
    // Previously hardcoded 2048 → 16,384 hops total (~1.9 MB) regardless of victim size.
    int n_rounds = (int)(g_topo.victim_elems / 8);
    printf("[make_rig] victim_elems=%zu  n_rounds=%d  footprint_hops=%d\n",
           g_topo.victim_elems, n_rounds, n_rounds * 8);
    Rig rig{};
    rig.n_rounds       = n_rounds;
    rig.stress_blocks  = g_topo.sm_count / 2;   // half the SMs for stressor
    rig.stress_threads = 128;
    if (w50_victim && g_victim_pad_mb > 0 && !g_victim_pad) {   // r7.2 1A: last cudaMalloc before the victim's
        CK(cudaMalloc(&g_victim_pad, (size_t)g_victim_pad_mb << 20));
        printf("victim_pad: %d MiB at %p\n", g_victim_pad_mb, g_victim_pad);
    }
    rig.victim   = (w50_victim && g_chain_seed_set)   // r7 B1: only warm_rig's victim, only with --chain-seed
                 ? chase_fill_private(g_topo.victim_elems, keep_host_victim, g_victim_rng, g_chain_seed)
                 : chase_fill(g_topo.victim_elems, keep_host_victim);
    if (w50_victim && g_victim_xor_kb > 0) victim_xor_remap(rig.victim, keep_host_victim);   // r7.2 1B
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

// NOTE ON warm_solo (~327 cyc) vs the ladder (~290 cyc): the H100 L2 is split into near and far
// partitions.  The working hypothesis is that k_warm's lines land in one partition and the
// timed chase pays far-partition latency (cited H800 figures: near ~258, far ~414).  This is a
// hypothesis, not a measurement from this harness; partition_probe (S11.1) is the check.
// The S11.3 threshold of 400 cyc covers both near and far L2 hits and sits below DRAM (~675).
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
// sv_override / ss_override: optional caller-owned streams (victim / stressor).  When set, the
// streams are used as-is and NOT destroyed here.  Used by S11.5 to run on green-context streams.
static Stat run_warm_conc(Rig& rig, const ChaseArr& stress, bool skip_flush,
                          OverlapGate* gate_out, size_t persist_bytes, float hit_ratio,
                          cudaStream_t sv_override = nullptr, cudaStream_t ss_override = nullptr) {
    *rig.d_stop = 0;
    *h_go = 0u;   // both kernels block until released below
    unsigned long long ts_init[2] = { UINT64_MAX, 0 };
    CK(cudaMemcpy(rig.d_ts, ts_init, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemset(rig.d_lat, 0, rig.n_rounds * sizeof(uint64_t)));
    CK(cudaMemset(rig.d_gt,  0, rig.n_rounds * 2 * sizeof(uint64_t)));

    const bool own_streams = (sv_override == nullptr);
    cudaStream_t s_stress = ss_override, s_victim = sv_override;
    if (own_streams) {
        CK(cudaStreamCreate(&s_stress));
        CK(cudaStreamCreate(&s_victim));
    }

    // Persistence window is set BEFORE the warm preload, so the warm loads on s_victim
    // are tagged persisting too.  rev10 set it after the warm, so the warm lines were
    // untagged and the window only tagged the timed kernel's accesses.
    // persist_bytes = 0 means no window and no budget change (plain warm_coex).
    cudaStreamAttrValue attr{};
    if (persist_bytes > 0) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes));
        attr.accessPolicyWindow.base_ptr  = rig.victim.d;
        attr.accessPolicyWindow.num_bytes = rig.victim.n * sizeof(uint32_t);
        attr.accessPolicyWindow.hitRatio  = hit_ratio;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        CK(cudaStreamSetAttribute(s_victim, cudaStreamAttributeAccessPolicyWindow, &attr));
    }

    static uint32_t* d_warmup_sink = nullptr;
    if (!d_warmup_sink) CK(cudaMalloc(&d_warmup_sink, sizeof(uint32_t)));
    int wthreads = 256;
    int wblocks = std::min((int)((rig.victim.n / 8 + wthreads - 1) / wthreads), g_topo.sm_count * 4);
    k_warm<<<wblocks, wthreads, 0, s_victim>>>(rig.victim.d, rig.victim.n, d_warmup_sink);
    CK(cudaStreamSynchronize(s_victim));
    if (!skip_flush) l2_flush();

    uint32_t stress_rounds = (uint32_t)rig.n_rounds * 32u;
    k_stressor<<<rig.stress_blocks, rig.stress_threads, 0, s_stress>>>(
        stress.d, (uint32_t)stress.n, stress_rounds,
        (volatile uint32_t*)rig.d_stop_dev, rig.d_ts, rig.d_sink + 1, d_go);

    k_victim<<<1, 32, 0, s_victim>>>(rig.victim.d, (uint32_t)rig.victim.n, rig.n_rounds,
                                      rig.d_lat, rig.d_gt, rig.d_sink, d_go);

    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);

    CK(cudaStreamSynchronize(s_victim));
    *rig.d_stop = 1;
    std::atomic_thread_fence(std::memory_order_release);
    CK(cudaStreamSynchronize(s_stress));
    // Reset sequence after a persisting arm: (1) stop tagging new accesses,
    // (2) drop currently tagged lines, (3) release the budget.  Omitting (2) leaves old
    // persisting lines in L2 and contaminates the next measurement.
    if (persist_bytes > 0) {
        attr.accessPolicyWindow.num_bytes = 0;
        CK(cudaStreamSetAttribute(s_victim, cudaStreamAttributeAccessPolicyWindow, &attr));
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }
    if (own_streams) {
        CK(cudaStreamDestroy(s_stress));
        CK(cudaStreamDestroy(s_victim));
    }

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

// Per-hop concurrent probe: one dependent chase, one latency per hop, gated on go_flag.
// rev17w: trailing params default nullptr, so every existing call site (none of which passes
// them) compiles and behaves exactly as before. The timed loop body (the 5 lines between the
// while-gate and *sink=idx) is BYTE-FOR-BYTE UNCHANGED from the base file -- every new line is
// before the loop (the gate, unchanged) or after it (smid_out, gt_last_out). gt_first_out is read
// right after the gate releases, before hop 0's clk_dep -- outside the per-hop timed region
// clk_dep measures, but technically still inside the kernel's wall time; see STEP D for the
// SASS check this still needs (confirming the compiler didn't reorder it past hop 0's own
// globaltimer-free loop body -- it has no data dependency forcing an order, which is a real,
// flagged risk, not assumed safe).
__global__ void k_concurrent_hops(
    const uint32_t* __restrict__ arr, uint32_t n, uint32_t hops,
    uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink,
    volatile uint32_t* go_flag,
    uint32_t* __restrict__ smid_out = nullptr,
    unsigned long long* __restrict__ gt_first_out = nullptr,
    unsigned long long* __restrict__ gt_last_out = nullptr) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    if (gt_first_out) {
        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        *gt_first_out = gt0;
    }
    // ---- UNCHANGED FROM BASE FILE: do not edit this loop ----
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) {
        uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx % n);
        uint64_t t1 = clk_dep(idx);
        lat_out[h] = (uint32_t)(t1 - t0);
    }
    // ---- end unchanged region ----
    if (gt_last_out) {
        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        *gt_last_out = gt1;
    }
    if (smid_out) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        *smid_out = smid;
    }
    *sink = idx;
}

// r7.3: k_concurrent_hops_rs = k_concurrent_hops (above, unchanged) plus the marked residency store before the
// go-flag spin. Used ONLY by measure_eviction_rate_real (--stressor-kind != chase). The go-flag spin itself is
// w6's (it reads host-mapped d_go, as k_concurrent_hops does); the handshake adds a store, not a poll.
__global__ void k_concurrent_hops_rs(
    const uint32_t* __restrict__ arr, uint32_t n, uint32_t hops,
    uint32_t* __restrict__ lat_out, uint32_t* __restrict__ sink,
    volatile uint32_t* go_flag,
    uint32_t* __restrict__ smid_out = nullptr,
    unsigned long long* __restrict__ gt_first_out = nullptr,
    unsigned long long* __restrict__ gt_last_out = nullptr,
    volatile unsigned long long* started_out = nullptr) {   // r7.3
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (started_out) {   // r7.3 handshake: one store to a host-mapped slot, then fence; no polling of it
        unsigned long long gs;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gs));
        *started_out = gs;
        __threadfence_system();
    }
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}
    if (gt_first_out) {
        unsigned long long gt0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
        *gt_first_out = gt0;
    }
    // ---- UNCHANGED FROM BASE FILE: do not edit this loop ----
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) {
        uint64_t t0 = clk_dep(idx);
        idx = ldcg(arr + idx % n);
        uint64_t t1 = clk_dep(idx);
        lat_out[h] = (uint32_t)(t1 - t0);
    }
    // ---- end unchanged region ----
    if (gt_last_out) {
        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        *gt_last_out = gt1;
    }
    if (smid_out) {
        uint32_t smid;
        asm("mov.u32 %0, %%smid;" : "=r"(smid));
        *smid_out = smid;
    }
    *sink = idx;
}

// Defined in §13; declared here because rho_confirm() calls it.
static void kmeans2(const std::vector<double>& v, double& c0, double& c1, size_t& n0, size_t& n1);

struct EvictPoint { double p50_cyc; double eviction_rate; };

// One eviction-rate point: warm victim, run a stressor of stressor_elems concurrently with
// per-hop probing of the victim, and return p50 and the fraction of hops above the L2/HBM
// midpoint.  The stressor stop uses the mapped host flag rig.d_stop, not a device memset:
// a memset on the legacy default stream would wait on the still-running stressor, and the
// stressor only stops after the flag is set, which would hang.
// rev17w: log_out captures the per-point fields --w50-log needs (victim/stressor smids,
// stressor rounds total, victim globaltimer first/last, stressor base ptr). nullptr (the
// default, and every pre-existing call site) skips all of it -- the device-side additions are
// themselves gated the same way inside k_concurrent_hops/k_stressor, so passing nullptr here
// reproduces the exact base-file kernel launches (same args count via the trailing defaults).
struct EvictPointLog {
    uint32_t victim_smid = 0;
    std::vector<uint32_t> stressor_smids;
    std::vector<unsigned long long> stressor_rounds_per_block;  // rev17w round 6
    unsigned long long stressor_rounds_total = 0;
    unsigned long long victim_gt_first = 0, victim_gt_last = 0;
    unsigned long long stressor_ts_min = 0, stressor_ts_max = 0;
    uintptr_t stressor_base_ptr = 0;
    // r7 side data; all empty/false unless the matching flag ran (written by write_variant_sidefiles).
    bool real_kind = false;                         // B5: stressor_rounds_*/stressor_ts_* have no meaning
    std::vector<unsigned long long> stamps;         // B3: [block][kStampCap][round, gt_ns]
    std::vector<uint32_t> stamp_counts;             // B3: stamps written per block (> cap = wrapped)
    std::vector<unsigned long long> markers;        // B5: [2*launch + {0 begin, 1 end}] globaltimer ns
    unsigned long long launches_overlapping = 0, overlap_ns = 0;   // B5
    double bytes_read = 0.0, bytes_written = 0.0;   // B5: analytic, per launch
    // r7.3 real-path diagnostics (dose.tsv, aggressor_smids.tsv); -1 = not measured
    double coverage = -1, max_gap_us = -1, first_launch_ratio = -1, median_gbps = -1, eff_clock_mhz = -1, resid_lead_us = 0;
    int residency_ok = -1, on_victim_sm = -1;
    std::vector<std::pair<uint32_t, uint32_t>> sm_counts;   // (smid, block launches), copy / fma only
};

// rev17w round 6, STEP 2 helpers -- all pure host-side arithmetic on data already collected
// by EvictPointLog/raw_out; no new device code, no new syncs.

// start_offset_ns = stressor_start - victim_start (signed: negative means stressor started
// first). overlap_frac = |stressor window ∩ victim window| / |victim window|, 0 if the victim
// window has zero length (never observed in practice, guarded rather than dividing by zero).
struct DerivedTiming { long long start_offset_ns; double overlap_frac; };
static DerivedTiming compute_derived_timing(unsigned long long victim_first, unsigned long long victim_last,
                                            unsigned long long stressor_min, unsigned long long stressor_max) {
    DerivedTiming d{};
    d.start_offset_ns = (long long)stressor_min - (long long)victim_first;
    long long victim_len = (long long)victim_last - (long long)victim_first;
    if (victim_len <= 0) { d.overlap_frac = 0.0; return d; }
    long long lo = std::max((long long)victim_first, (long long)stressor_min);
    long long hi = std::min((long long)victim_last,  (long long)stressor_max);
    long long overlap = std::max(0LL, hi - lo);
    d.overlap_frac = (double)overlap / (double)victim_len;
    return d;
}

// Eviction fraction within one quarter of the hop array, by POSITION (hop index), not by
// value -- Q1 = hops[0 .. n/4), ..., Q4 = hops[3n/4 .. n). This is the transient-vs-plateau
// split STEP 3 asks for: Q1 is whatever the stressor's ramp-up looked like during this point's
// probe; Q3-Q4 is deep into the steady state. Returns 0.0 for an empty quarter (n < 4).
static void quartile_evict_fracs(const std::vector<uint32_t>& raw, double thr, double out4[4]) {
    size_t n = raw.size();
    for (int q = 0; q < 4; ++q) {
        size_t lo = n * q / 4, hi = n * (q + 1) / 4;
        if (hi <= lo) { out4[q] = 0.0; continue; }
        size_t hit = 0;
        for (size_t i = lo; i < hi; ++i) if (raw[i] > thr) ++hit;
        out4[q] = (double)hit / (double)(hi - lo);
    }
}

// n_distinct_stressor_sms: just a distinct-count over the already-collected raw smid list --
// no new device code, no SM-side map (none exists yet; this file does not invent one).
static int n_distinct_u32(const std::vector<uint32_t>& v) {
    std::vector<uint32_t> s(v);
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return (int)s.size();
}

// min/median/max of a non-empty unsigned long long vector (rounds-per-block).
struct MinMedMax { double lo, med, hi; };
static MinMedMax min_med_max_u64(std::vector<unsigned long long> v) {
    MinMedMax r{0, 0, 0};
    if (v.empty()) return r;
    std::sort(v.begin(), v.end());
    r.lo = (double)v.front();
    r.hi = (double)v.back();
    size_t n = v.size();
    r.med = (n % 2) ? (double)v[n / 2] : ((double)v[n / 2 - 1] + (double)v[n / 2]) / 2.0;
    return r;
}

// Side file for the raw per-block smid list -- STEP 2 explicitly says NOT inline in points.tsv.
// One file per point: <outpath>/smids_r<rep>_<point_idx>.txt, one smid per line.
// rev17w round 6, STEP 3: eviction fraction over an arbitrary [lo_frac,hi_frac) window of a
// point's hop array, by position. Generalises quartile_evict_fracs (whole=[0,1), Q1=[0,0.25),
// Q3-Q4(plateau)=[0.5,1)) into one function the W50-three-ways report below reuses.
static double window_evict_frac(const std::vector<uint32_t>& raw, double lo_frac, double hi_frac, double thr) {
    size_t n = raw.size();
    size_t lo = (size_t)(n * lo_frac), hi = (size_t)(n * hi_frac);
    if (hi <= lo) return 0.0;
    size_t hit = 0;
    for (size_t i = lo; i < hi; ++i) if (raw[i] > thr) ++hit;
    return (double)hit / (double)(hi - lo);
}
// Linear interpolation of the first 0.5 crossing of rate(x), x ascending. NaN if none (never
// crosses 0.5 anywhere in the swept range) -- the caller must check with std::isnan, not treat
// NaN as a number.
static double interp_w50(const std::vector<double>& x, const std::vector<double>& rate) {
    for (size_t i = 0; i + 1 < rate.size(); ++i)
        if (rate[i] < 0.5 && rate[i + 1] >= 0.5)
            return x[i] + (0.5 - rate[i]) * (x[i + 1] - x[i]) / (rate[i + 1] - rate[i]);
    return std::nan("");
}

static void write_smids_sidefile(const std::vector<uint32_t>& smids, int rep, int point_idx) {
    std::string fn = fmt("smids_r%d_%d.txt", rep, point_idx);
    std::string full = outpath(fn.c_str());
    FILE* fp = fopen(full.c_str(), "w");
    if (!fp) { perror(full.c_str()); return; }
    for (uint32_t s : smids) fprintf(fp, "%u\n", s);
    fclose(fp);
}

// r7: one points.tsv row, same columns and formats as the floor/coarse rows in rho_confirm. Used for
// the B2 duplicate point and, in B5 real-kernel mode, for every row: there the stressor-side fields
// with no meaning (rounds total, rounds/block min/med/max, distinct SMs, stressor_ts_min/max and the
// start_offset/overlap_frac derived from them) are written as -1, never 0. dose.tsv has the overlap.
static void write_points_row_r7(int rep, int point_idx, const char* label, double mb, const EvictPointLog& lg,
                                const std::vector<uint32_t>& raw, double thr_raw, double sweep_hz, double wall_s,
                                const Rig& rig, const std::string& null_field) {
    if (!g_points_tsv) return;
    std::string smids_file = fmt("smids_r%d_%d.txt", rep, point_idx);
    int cpu; int cpu_node = numa_node_of_current_cpu(cpu);
    int stop_node = numa_node_of_address((void*)rig.d_stop);
    double q4[4]; quartile_evict_fracs(raw, thr_raw, q4);
    std::string sf, df;
    if (lg.real_kind) {
        sf = "-1\t-1\t-1\t-1\t-1\t-1\t-1";
        df = "-1\t-1";
    } else {
        MinMedMax rb = min_med_max_u64(lg.stressor_rounds_per_block);
        DerivedTiming dt = compute_derived_timing(lg.victim_gt_first, lg.victim_gt_last,
                                                  lg.stressor_ts_min, lg.stressor_ts_max);
        sf = fmt("%llu\t%.1f\t%.1f\t%.1f\t%d\t%llu\t%llu", lg.stressor_rounds_total, rb.lo, rb.med, rb.hi,
                 n_distinct_u32(lg.stressor_smids), lg.stressor_ts_min, lg.stressor_ts_max);
        df = fmt("%lld\t%.4f", dt.start_offset_ns, dt.overlap_frac);
    }
    fprintf(g_points_tsv,
        "%d\t%d\t%s\t%.4f\t%u\t%s\t%s\t%llu\t%llu\t%s\t"
        "%p\t%p\t%.1f\t%.6g\t%.6f\t"
        "%d\t%d\t%d\t%s\t"
        "%.4f\t%.4f\t%.4f\t%.4f\n",
        rep, point_idx, label, mb, lg.victim_smid, smids_file.c_str(), sf.c_str(),
        lg.victim_gt_first, lg.victim_gt_last, df.c_str(),
        (void*)rig.victim.d, (void*)lg.stressor_base_ptr, thr_raw, sweep_hz, wall_s,
        cpu, cpu_node, stop_node, null_field.c_str(),
        q4[0], q4[1], q4[2], q4[3]);
}

// r7 side files, opened on first use, header once. One file each (not one per point), so every
// row carries rep, point_idx and stressor_mb ahead of the columns the spec names.
static FILE* g_r7_stamps_tsv   = nullptr;   // B3 stressor_stamps.tsv
static FILE* g_r7_launches_tsv = nullptr;   // B5 stressor_launches.tsv
static FILE* g_r7_dose_tsv     = nullptr;   // B5 dose.tsv
static FILE* g_r7_smids_tsv    = nullptr;   // r7.3 aggressor_smids.tsv
static FILE* r7_open(FILE*& f, const char* name, const char* header) {
    if (f) return f;
    std::string full = outpath(name);
    f = fopen(full.c_str(), "w");
    if (!f) { perror(full.c_str()); return nullptr; }
    fputs(header, f);
    return f;
}
static void write_variant_sidefiles(const EvictPointLog& lg, int rep, int point_idx, double mb) {
    if (!lg.stamp_counts.empty() &&
        r7_open(g_r7_stamps_tsv, "stressor_stamps.tsv", "rep\tpoint_idx\tstressor_mb\tblock\tstamp_idx\tround\tgt_ns\n")) {
        for (size_t b = 0; b < lg.stamp_counts.size(); ++b) {
            uint32_t cnt = lg.stamp_counts[b];
            uint32_t first = cnt > kStampCap ? cnt - kStampCap : 0;   // a wrapped ring keeps the newest kStampCap
            for (uint32_t k = first; k < cnt; ++k) {
                size_t slot = b * kStampCap + (k % kStampCap);
                fprintf(g_r7_stamps_tsv, "%d\t%d\t%.4f\t%zu\t%u\t%llu\t%llu\n", rep, point_idx, mb, b, k,
                        lg.stamps[2 * slot + 0], lg.stamps[2 * slot + 1]);
            }
        }
        fflush(g_r7_stamps_tsv);
    }
    if (!lg.real_kind) return;
    const double bpl = lg.bytes_read + lg.bytes_written;   // analytic bytes per launch
    if (r7_open(g_r7_launches_tsv, "stressor_launches.tsv",
                "rep\tpoint_idx\tstressor_mb\tlaunch\tgt_begin_ns\tgt_end_ns\tachieved_GBps\n")) {   // r7.3: GB/s
        for (size_t i = 0; 2 * i + 1 < lg.markers.size(); ++i) {
            const unsigned long long b = lg.markers[2 * i], e = lg.markers[2 * i + 1];
            fprintf(g_r7_launches_tsv, "%d\t%d\t%.4f\t%zu\t%llu\t%llu\t%.2f\n", rep, point_idx, mb, i, b, e,
                    (b && e > b) ? bpl / (double)(e - b) : -1.0);   // B/ns = GB/s; -1 = unwritten marker
        }
        fflush(g_r7_launches_tsv);
    }
    if (r7_open(g_r7_dose_tsv, "dose.tsv",
                "rep\tpoint_idx\tlevel\tkind\tlaunches_total\tlaunches_overlapping_victim\toverlap_ns\t"
                "bytes_per_launch\tbytes_moved_analytic\tbytes_read_per_launch\tbytes_written_per_launch\t"
                "coverage\tmax_gap_us\tfirst_launch_ratio\tmedian_achieved_GBps\teff_clock_MHz\t"
                "residency_ok\tresid_lead_us\taggressor_on_victim_sm\n")) {
        // ANALYTIC: bytes_moved_analytic = bytes_per_launch x launches_overlapping_victim -- not measured traffic,
        // and a launch that only partly overlaps the victim window counts in full.
        fprintf(g_r7_dose_tsv, "%d\t%d\t%.4f\t%s\t%zu\t%llu\t%llu\t%.0f\t%.0f\t%.0f\t%.0f\t%.4f\t%.2f\t%.3f\t%.2f\t%.1f\t%d\t%.2f\t%d\n",
                rep, point_idx, mb, r7_kind_name(g_stressor_kind), lg.markers.size() / 2,
                lg.launches_overlapping, lg.overlap_ns, bpl, bpl * (double)lg.launches_overlapping,
                lg.bytes_read, lg.bytes_written, lg.coverage, lg.max_gap_us, lg.first_launch_ratio,
                lg.median_gbps, lg.eff_clock_mhz, lg.residency_ok, lg.resid_lead_us, lg.on_victim_sm);
        fflush(g_r7_dose_tsv);
    }
    if (!lg.sm_counts.empty() && r7_open(g_r7_smids_tsv, "aggressor_smids.tsv",
                "rep\tpoint_idx\tstressor_mb\tkind\tsmid\tblock_launches\tvictim_smid\n")) {   // r7.3
        for (const auto& c : lg.sm_counts)
            fprintf(g_r7_smids_tsv, "%d\t%d\t%.4f\t%s\t%u\t%u\t%u\n", rep, point_idx, mb,
                    r7_kind_name(g_stressor_kind), c.first, c.second, lg.victim_smid);
        fflush(g_r7_smids_tsv);
    }
}
#ifdef WITH_CUBLAS
static cublasHandle_t g_cublas = nullptr;            // r7 B5: created once, destroyed in r7_close()
static void* g_cublas_ws = nullptr;                  // r7.3: explicit workspace for the bf16 kinds
#endif
static unsigned long long* g_markers_d = nullptr;    // r7 B5: 2 x g_stressor_max_launches, allocated once
// r7: close side files and release B5 state. A no-op when no r7 flag ran.
static void r7_close() {
    if (g_r7_stamps_tsv)   { fclose(g_r7_stamps_tsv);   g_r7_stamps_tsv = nullptr; }
    if (g_r7_launches_tsv) { fclose(g_r7_launches_tsv); g_r7_launches_tsv = nullptr; }
    if (g_r7_dose_tsv)     { fclose(g_r7_dose_tsv);     g_r7_dose_tsv = nullptr; }
    if (g_r7_smids_tsv)    { fclose(g_r7_smids_tsv);    g_r7_smids_tsv = nullptr; }   // r7.3
#ifdef WITH_CUBLAS
    if (g_cublas) { cublasDestroy(g_cublas); g_cublas = nullptr; }
    if (g_cublas_ws) { cudaFree(g_cublas_ws); g_cublas_ws = nullptr; }   // r7.3
#endif
    if (g_markers_d) { cudaFree(g_markers_d); g_markers_d = nullptr; }
    if (g_victim_pad) { cudaFree(g_victim_pad); g_victim_pad = nullptr; }   // r7.2 1A
    if (g_r7_cov_min <= 1.0) printf("coverage_min: %.4f\n", g_r7_cov_min);   // r7.3: real path ran
    if (g_r7_resid_fails > 0) {   // r7.3: a residency timeout fails the run
        printf("residency: FAIL on %d point(s); run failed\n", g_r7_resid_fails);
        fflush(stdout); exit(3);
    }
}

// r7 B3/B4: launch the k_stressor_x instantiation matching the active flags (never <false,false,false>:
// with no variant flag the caller launches k_stressor itself).
static void launch_stressor_x(int blocks, int threads, cudaStream_t s, const uint32_t* arr, uint32_t n,
                              uint32_t rounds, volatile uint32_t* stop, unsigned long long* ts, uint32_t* sink,
                              volatile uint32_t* go, uint32_t* smid, unsigned long long* rounds_total,
                              unsigned long long* rounds_pb, unsigned long long* stamps, uint32_t* stamp_count,
                              unsigned long long* thr_ts) {
    const bool S = g_stamp_every > 0, P = g_flag_poll_every > 0, T = g_ts_atomics_off;
#define R7_LAUNCH(a, b, c) k_stressor_x<a, b, c><<<blocks, threads, 0, s>>>(arr, n, rounds, stop, ts, sink, go, \
        smid, rounds_total, rounds_pb, (uint32_t)g_flag_poll_every, (uint32_t)g_stamp_every, kStampCap,       \
        stamps, stamp_count, thr_ts)
    if      ( S &&  P &&  T) R7_LAUNCH(true,  true,  true);
    else if ( S &&  P && !T) R7_LAUNCH(true,  true,  false);
    else if ( S && !P &&  T) R7_LAUNCH(true,  false, true);
    else if ( S && !P && !T) R7_LAUNCH(true,  false, false);
    else if (!S &&  P &&  T) R7_LAUNCH(false, true,  true);
    else if (!S &&  P && !T) R7_LAUNCH(false, true,  false);
    else if (!S && !P &&  T) R7_LAUNCH(false, false, true);
    else { fprintf(stderr, "launch_stressor_x: no variant flag active (host bug)\n"); exit(1); }
#undef R7_LAUNCH
}

static bool r7_event_done(cudaEvent_t e) {
    cudaError_t q = cudaEventQuery(e);
    if (q == cudaSuccess) return true;
    if (q != cudaErrorNotReady) CK(q);
    return false;
}

static EvictPoint measure_eviction_rate_real(Rig& rig, size_t stressor_elems, int n_hops, double l2_lat,
                                             double hbm_lat, std::vector<uint32_t>* raw_out, double thr_override,
                                             EvictPointLog* log_out, bool skip_warm);

static EvictPoint measure_eviction_rate(
    Rig& rig, size_t stressor_elems, int n_hops,
    double l2_lat, double hbm_lat, std::vector<uint32_t>* raw_out = nullptr,
    double thr_override = 0.0, EvictPointLog* log_out = nullptr,
    bool skip_warm = false) {   // r7: skip_warm only for --dup-skip-warm; false at every r6 call site

    if (g_stressor_kind != SK_CHASE)   // r7 B5: real-kernel co-runner, its own path; chase continues below
        return measure_eviction_rate_real(rig, stressor_elems, n_hops, l2_lat, hbm_lat, raw_out, thr_override,
                                          log_out, skip_warm);

    static uint32_t* d_es = nullptr;
    if (!d_es) CK(cudaMalloc(&d_es, sizeof(uint32_t)));
    int wt = 256;
    int wb = std::min((int)((rig.victim.n/8+wt-1)/wt), g_topo.sm_count*4);
    if (!skip_warm)   // r7
        k_warm<<<wb, wt>>>(rig.victim.d, rig.victim.n, d_es);
    CK(cudaDeviceSynchronize());

    ChaseArr sw = g_stressor_seed_set   // r7 B1: private stream, global rand() still advanced exactly as r6
                ? chase_fill_private(stressor_elems, false, g_stressor_rng, g_stressor_seed)
                : chase_fill(stressor_elems);
    uint32_t* d_hlat; uint32_t* d_hsink;
    CK(cudaMalloc(&d_hlat,  n_hops * sizeof(uint32_t)));
    CK(cudaMalloc(&d_hsink, sizeof(uint32_t)));

    // rev17w logging buffers: allocated only when log_out is requested, freed before return.
    uint32_t* d_victim_smid = nullptr;
    unsigned long long* d_gt_first = nullptr, * d_gt_last = nullptr;
    uint32_t* d_stressor_smid = nullptr;
    unsigned long long* d_rounds_total = nullptr;
    unsigned long long* d_rounds_per_block = nullptr;
    if (log_out) {
        CK(cudaMalloc(&d_victim_smid, sizeof(uint32_t)));
        CK(cudaMalloc(&d_gt_first, sizeof(unsigned long long)));
        CK(cudaMalloc(&d_gt_last,  sizeof(unsigned long long)));
        CK(cudaMalloc(&d_stressor_smid, rig.stress_blocks * sizeof(uint32_t)));
        CK(cudaMalloc(&d_rounds_total, sizeof(unsigned long long)));
        CK(cudaMemset(d_rounds_total, 0, sizeof(unsigned long long)));
        CK(cudaMalloc(&d_rounds_per_block, rig.stress_blocks * sizeof(unsigned long long)));
    }
    // r7 B3/B4 buffers; nullptr unless the matching flag is given.
    unsigned long long* d_thr_ts = nullptr; unsigned long long* d_stamps = nullptr; uint32_t* d_stamp_count = nullptr;
    const int n_stress_thr = rig.stress_blocks * rig.stress_threads;
    if (g_ts_atomics_off) CK(cudaMalloc(&d_thr_ts, 2 * (size_t)n_stress_thr * sizeof(unsigned long long)));
    if (g_stamp_every > 0) {
        CK(cudaMalloc(&d_stamps, 2 * (size_t)rig.stress_blocks * kStampCap * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_stamp_count, rig.stress_blocks * sizeof(uint32_t)));
        CK(cudaMemset(d_stamp_count, 0, rig.stress_blocks * sizeof(uint32_t)));
    }

    *h_go = 0u;
    *rig.d_stop = 0u;
    unsigned long long ts_init[2] = { UINT64_MAX, 0 };
    CK(cudaMemcpy(rig.d_ts, ts_init, 2 * sizeof(unsigned long long), cudaMemcpyHostToDevice));

    cudaStream_t s_stress, s_victim;
    CK(cudaStreamCreate(&s_stress));
    CK(cudaStreamCreate(&s_victim));

    // rev17w --stop-flag-device: an opt-in alternate stop path. The base file's stop flag is
    // host-pinned mapped memory (rig.d_stop_dev), so every "if (*stop_flag)" read inside
    // k_stressor's loop is a PCIe round-trip load, which has its own, unmeasured poll cost
    // baked into the loop's steady-state throughput. This arm instead gives the stressor a
    // plain DEVICE-memory flag (d_stop_true, local to the GPU, cheap to poll) and stops it by
    // pushing one byte over on a THIRD, dedicated non-blocking stream (s_stop) via
    // cudaMemcpyAsync, instead of a host store to mapped memory. Comparing k_stressor's own
    // rounds/s between the two arms isolates whether mapped-memory polling itself is a
    // confound in interpreting stressor throughput (one of F18's candidate causes). Default
    // (flag off) is the exact base-file stop_flag_dev path -- UNCHANGED.
    static uint32_t* d_stop_true = nullptr;
    static cudaStream_t s_stop = nullptr;
    volatile uint32_t* stop_ptr_for_kernel = (volatile uint32_t*)rig.d_stop_dev;
    if (g_stop_flag_device) {
        if (!d_stop_true && g_flag_offset > 0) {   // r7 B4 --flag-offset: same kind of allocation, flag BYTES in
            char* d_stop_base = nullptr;
            CK(cudaMalloc(&d_stop_base, (size_t)g_flag_offset + sizeof(uint32_t)));
            d_stop_true = (uint32_t*)(d_stop_base + g_flag_offset);
            printf("flag_offset: alloc=%p flag=%p (+%ld B)\n", (void*)d_stop_base, (void*)d_stop_true, g_flag_offset);
        }
        if (!d_stop_true) CK(cudaMalloc(&d_stop_true, sizeof(uint32_t)));
        if (!s_stop) CK(cudaStreamCreate(&s_stop));
        uint32_t zero = 0u;
        CK(cudaMemcpyAsync(d_stop_true, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, s_stop));
        CK(cudaStreamSynchronize(s_stop));  // must land before the stressor launch reads it
        stop_ptr_for_kernel = (volatile uint32_t*)d_stop_true;
    }

    uint32_t stress_rounds = 65536u;
    if (r7_stressor_variant())   // r7 B3/B4: k_stressor_x; otherwise the r6 launch below, unchanged
        launch_stressor_x(rig.stress_blocks, rig.stress_threads, s_stress, sw.d, (uint32_t)sw.n, stress_rounds,
                          stop_ptr_for_kernel, rig.d_ts, rig.d_sink + 1, d_go, d_stressor_smid, d_rounds_total,
                          d_rounds_per_block, d_stamps, d_stamp_count, d_thr_ts);
    else
    k_stressor<<<rig.stress_blocks, rig.stress_threads, 0, s_stress>>>(
        sw.d, (uint32_t)sw.n, stress_rounds,
        stop_ptr_for_kernel,
        rig.d_ts, rig.d_sink + 1, d_go, d_stressor_smid, d_rounds_total, d_rounds_per_block);
    k_concurrent_hops<<<1, 32, 0, s_victim>>>(
        rig.victim.d, (uint32_t)rig.victim.n,
        (uint32_t)n_hops, d_hlat, d_hsink, d_go, d_victim_smid, d_gt_first, d_gt_last);

    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);
    CK(cudaStreamSynchronize(s_victim));
    if (g_stop_flag_device) {
        uint32_t one = 1u;
        CK(cudaMemcpyAsync(d_stop_true, &one, sizeof(uint32_t), cudaMemcpyHostToDevice, s_stop));
    } else {
        *rig.d_stop = 1u;
        std::atomic_thread_fence(std::memory_order_release);
    }
    CK(cudaStreamSynchronize(s_stress));

    CK(cudaStreamDestroy(s_stress));
    CK(cudaStreamDestroy(s_victim));

    if (log_out) {
        log_out->stressor_base_ptr = (uintptr_t)sw.d;
        unsigned long long ts_read[2] = {0, 0};
        CK(cudaMemcpy(ts_read, rig.d_ts, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        log_out->stressor_ts_min = ts_read[0];
        log_out->stressor_ts_max = ts_read[1];
        CK(cudaMemcpy(&log_out->victim_smid, d_victim_smid, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&log_out->victim_gt_first, d_gt_first, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&log_out->victim_gt_last,  d_gt_last,  sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&log_out->stressor_rounds_total, d_rounds_total, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        log_out->stressor_smids.resize(rig.stress_blocks);
        CK(cudaMemcpy(log_out->stressor_smids.data(), d_stressor_smid,
                      rig.stress_blocks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        log_out->stressor_rounds_per_block.resize(rig.stress_blocks);
        CK(cudaMemcpy(log_out->stressor_rounds_per_block.data(), d_rounds_per_block,
                      rig.stress_blocks * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        cudaFree(d_victim_smid); cudaFree(d_gt_first); cudaFree(d_gt_last);
        cudaFree(d_stressor_smid); cudaFree(d_rounds_total); cudaFree(d_rounds_per_block);
    }
    // r7 B4 --ts-atomics-off: host min/max over the per-thread first/last stamps, into the same log
    // fields the atomics' rig.d_ts values went to (rig.d_ts was not written this point).
    if (d_thr_ts) {
        std::vector<unsigned long long> h_thr(2 * (size_t)n_stress_thr);
        CK(cudaMemcpy(h_thr.data(), d_thr_ts, h_thr.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        unsigned long long mn = UINT64_MAX, mx = 0;
        for (int t = 0; t < n_stress_thr; ++t) { mn = std::min(mn, h_thr[2 * t]); mx = std::max(mx, h_thr[2 * t + 1]); }
        if (log_out) { log_out->stressor_ts_min = mn; log_out->stressor_ts_max = mx; }
        cudaFree(d_thr_ts);
    }
    // r7 B3 stamps: copied into log_out for write_variant_sidefiles; ring wrap is reported, not silent.
    if (d_stamps) {
        std::vector<uint32_t> h_cnt(rig.stress_blocks);
        CK(cudaMemcpy(h_cnt.data(), d_stamp_count, h_cnt.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t max_cnt = *std::max_element(h_cnt.begin(), h_cnt.end());
        if (max_cnt > kStampCap)
            printf("[stamps] WARN: a block wrote %u stamps > ring cap %u at %.4f MiB; only the newest %u per block "
                   "kept (raise --stressor-stamp-every)\n", max_cnt, kStampCap,
                   stressor_elems * sizeof(uint32_t) / 1048576.0, kStampCap);
        if (log_out) {
            log_out->stamp_counts = h_cnt;
            log_out->stamps.resize(2 * (size_t)rig.stress_blocks * kStampCap);
            CK(cudaMemcpy(log_out->stamps.data(), d_stamps, log_out->stamps.size() * sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
        }
        cudaFree(d_stamps); cudaFree(d_stamp_count);
    }

    cudaFree(sw.d);

    std::vector<uint32_t> h_hlat(n_hops);
    CK(cudaMemcpy(h_hlat.data(), d_hlat, n_hops * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_hlat); cudaFree(d_hsink);
    if (raw_out) *raw_out = h_hlat;

    // Eviction = hop latency above the L2/HBM midpoint.  k-means nearest-centroid was tried
    // first: on a clean L2-only run it splits L2 noise into two near clusters and reports
    // ~50% eviction, because the upper L2 cluster is always closer to HBM latency.
    // thr_override > 0 replaces the nominal threshold (clock-normalised by the caller).
    const double thr = thr_override > 0.0 ? thr_override : (l2_lat + hbm_lat) / 2.0;
    std::vector<double> hv(h_hlat.begin(), h_hlat.end());
    size_t n_hbm = 0;
    for (double x : hv) if (x > thr) ++n_hbm;
    std::sort(hv.begin(), hv.end());
    return { hv[hv.size() / 2], (double)n_hbm / n_hops };
}

// r7 B5: --stressor-kind {copy,gemv,fma}. Same victim, warm, level size and outputs as the chase path;
// the co-runner is a real kernel relaunched on its own non-blocking stream until the victim finishes.
// No in-kernel stop flag and no shared atomics anywhere on this path. Order:
//   prime (one untimed launch of every kernel used, so no module load / cuBLAS first-call setup happens
//   while the victim spins) -> warm -> victim launched first, spinning on the go flag -> host enqueues
//   [marker begin, stressor, marker end] with at most kStressorQueueDepth launches outstanding -> go flag
//   set once launch K has completed (steady state) -> stop enqueueing when the victim's completion event
//   fires (or at --stressor-max-launches) -> drain. Markers add launch gaps; they are not optimised away.
struct RealArgs {   // r7.3: everything one launch of the selected kind needs
    void* b0 = nullptr; void* b1 = nullptr; void* b2 = nullptr;
    size_t n4 = 0; int gm = 0; int blocks = 0, threads = 0;
    unsigned int* sm_hist = nullptr;                                   // copy / fma
    const uint32_t* chain = nullptr; uint32_t chain_n = 0;             // chase_real
    unsigned long long* ts = nullptr; uint32_t* sink = nullptr;
    volatile uint32_t* stop0 = nullptr; volatile uint32_t* go1 = nullptr;
};
static void r7_launch_real(cudaStream_t s, const RealArgs& a) {
    if (g_stressor_kind == SK_COPY) {
        k_copy_f4<<<a.blocks, 1024, 0, s>>>((const float4*)a.b0, (float4*)a.b1, a.n4, a.sm_hist);
    } else if (g_stressor_kind == SK_FMA) {
        k_fma_loop<<<a.blocks, a.threads, 0, s>>>((float*)a.b0, kFmaIters, a.sm_hist);
    } else if (g_stressor_kind == SK_CHASE_REAL) {   // r7.3 positive control: the unmodified w6 k_stressor, finite
        k_stressor<<<a.blocks, a.threads, 0, s>>>(a.chain, a.chain_n, kChaseRealRounds, a.stop0, a.ts, a.sink, a.go1);
    } else if (g_stressor_kind == SK_NONE) {
        // r7.3 no-aggressor control: nothing between the markers
    } else {
#ifdef WITH_CUBLAS
        const float alpha = 1.0f, beta = 0.0f;   // beta = 0: the output is written, not read
        cublasStatus_t st;
        if (g_stressor_kind == SK_GEMV) {
            st = cublasSgemv(g_cublas, CUBLAS_OP_N, a.gm, a.gm, &alpha, (const float*)a.b0, a.gm,
                             (const float*)a.b1, 1, &beta, (float*)a.b2, 1);
        } else {
            // r7.3 bf16 QKV projection, row-major PyTorch convention: Y[M,N] = X[M,K] * W[N,K]^T.
            // cuBLAS is column-major: row-major W[N,K] is the column-major K x N matrix A (lda = K), X[M,K] is
            // K x M (ldb = K) and Y[M,N] is N x M (ldc = N). So compute C = A^T * B: transa = T, transb = N,
            // m = N, n = M, k = K. bf16 in and out, fp32 accumulate (CUBLAS_COMPUTE_32F), default algorithm.
            const int M = (g_stressor_kind == SK_GEMM_BF16) ? g_gemm_m : 1;   // gemv_bf16 = batch 1
            st = cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, kQkvN, M, kQkvK, &alpha,
                              a.b0, CUDA_R_16BF, kQkvK, a.b1, CUDA_R_16BF, kQkvK, &beta,
                              a.b2, CUDA_R_16BF, kQkvN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %s failed: %d\n", r7_kind_name(g_stressor_kind), (int)st); exit(1); }
#else
        fprintf(stderr, "--stressor-kind %s needs a -DWITH_CUBLAS -lcublas build\n", r7_kind_name(g_stressor_kind)); exit(1);
#endif
    }
}

static EvictPoint measure_eviction_rate_real(Rig& rig, size_t stressor_elems, int n_hops, double l2_lat,
                                             double hbm_lat, std::vector<uint32_t>* raw_out, double thr_override,
                                             EvictPointLog* log_out, bool skip_warm) {
    const size_t S = stressor_elems * sizeof(uint32_t);   // footprint in bytes: the level's MiB, as in chase
    const double mb = S / 1048576.0;
    const int blocks = rig.stress_blocks, threads = rig.stress_threads;   // 66, 128 on H100 (chase geometry)

    // Stressor buffers. Contents do not affect traffic; zeroed so every launch reads the same data.
    void* b0 = nullptr; void* b1 = nullptr; void* b2 = nullptr;
    size_t n4 = 0; int gm = 0;
    double bytes_read = 0.0, bytes_written = 0.0;
    ChaseArr swc{};   // r7.3 chase_real chain
    if (g_stressor_kind == SK_COPY) {
        n4 = (S / 2) / sizeof(float4);
        CK(cudaMalloc(&b0, n4 * sizeof(float4))); CK(cudaMemset(b0, 0, n4 * sizeof(float4)));
        CK(cudaMalloc(&b1, n4 * sizeof(float4))); CK(cudaMemset(b1, 0, n4 * sizeof(float4)));
        bytes_read = bytes_written = (double)n4 * sizeof(float4);
    } else if (g_stressor_kind == SK_GEMV) {
        gm = (int)std::floor(std::sqrt((double)S / sizeof(float)));   // m = n, A = gm*gm floats <= S
        CK(cudaMalloc(&b0, (size_t)gm * gm * sizeof(float))); CK(cudaMemset(b0, 0, (size_t)gm * gm * sizeof(float)));
        CK(cudaMalloc(&b1, (size_t)gm * sizeof(float)));      CK(cudaMemset(b1, 0, (size_t)gm * sizeof(float)));
        CK(cudaMalloc(&b2, (size_t)gm * sizeof(float)));      CK(cudaMemset(b2, 0, (size_t)gm * sizeof(float)));
        bytes_read = ((double)gm * gm + gm) * sizeof(float);   // A + x
        bytes_written = (double)gm * sizeof(float);             // y
        printf("[gemv] level=%.4f MiB  m=n=%d  A=%zu B\n", mb, gm, (size_t)gm * gm * sizeof(float));
    } else if (g_stressor_kind == SK_GEMV_BF16 || g_stressor_kind == SK_GEMM_BF16) {   // r7.3: fixed shape, S unused
        const size_t M = (g_stressor_kind == SK_GEMM_BF16) ? (size_t)g_gemm_m : 1;
        const size_t wb = (size_t)kQkvN * kQkvK * 2, xb = M * kQkvK * 2, yb = M * kQkvN * 2;   // bf16 = 2 B
        CK(cudaMalloc(&b0, wb)); CK(cudaMemset(b0, 0, wb));
        CK(cudaMalloc(&b1, xb)); CK(cudaMemset(b1, 0, xb));
        CK(cudaMalloc(&b2, yb)); CK(cudaMemset(b2, 0, yb));
        bytes_read = (double)(wb + xb); bytes_written = (double)yb;   // one pass, ignoring tile re-reads
        printf("[%s] level=%.4f MiB (footprint fixed, level unused): Y[%zu,%d] = X[%zu,%d] W[%d,%d]^T bf16; %zu B read, %zu B written\n",
               r7_kind_name(g_stressor_kind), mb, M, kQkvN, M, kQkvK, kQkvN, kQkvK, wb + xb, yb);
    } else if (g_stressor_kind == SK_CHASE_REAL) {   // r7.3: w6's per-point stressor chain, same rand() position
        swc = g_stressor_seed_set ? chase_fill_private(stressor_elems, false, g_stressor_rng, g_stressor_seed)
                                  : chase_fill(stressor_elems);
        bytes_read = (double)blocks * threads * kChaseRealRounds * 8 * sizeof(uint32_t);   // words requested, not sectors
    } else if (g_stressor_kind == SK_NONE) {
        // r7.3 no-aggressor control: nothing allocated
    } else {   // SK_FMA
        CK(cudaMalloc(&b0, (size_t)blocks * threads * sizeof(float)));
        bytes_written = (double)blocks * threads * sizeof(float);   // the one anti-DCE store per thread
    }

    cudaStream_t s_stress, s_victim;
    CK(cudaStreamCreateWithFlags(&s_stress, cudaStreamNonBlocking));
    CK(cudaStreamCreate(&s_victim));
#ifdef WITH_CUBLAS
    if (g_stressor_kind == SK_GEMV || g_stressor_kind == SK_GEMV_BF16 || g_stressor_kind == SK_GEMM_BF16) {
        if (!g_cublas) {
            if (cublasCreate(&g_cublas) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); exit(1); }
            int v = -1; cublasMath_t mm = CUBLAS_DEFAULT_MATH;   // r7.3: what the handle actually reports, once
            cublasGetVersion(g_cublas, &v); cublasGetMathMode(g_cublas, &mm);
            printf("cublas_handle: cublasGetVersion=%d math_mode=%d\n", v, (int)mm);
        }
        if (cublasSetStream(g_cublas, s_stress) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasSetStream failed\n"); exit(1); }
        if (g_stressor_kind != SK_GEMV) {   // r7.3: setStream resets the workspace, so set it after; gemv stays as in r7
            if (!g_cublas_ws) CK(cudaMalloc(&g_cublas_ws, kCublasWsBytes));
            if (cublasSetWorkspace(g_cublas, g_cublas_ws, kCublasWsBytes) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasSetWorkspace failed\n"); exit(1); }
        }
    }
#endif
    if (!g_markers_d) CK(cudaMalloc(&g_markers_d, 2 * (size_t)g_stressor_max_launches * sizeof(unsigned long long)));

    // r7.3 launch arguments, %smid histogram (copy / fma) and the chase_real release/stop flags (device memory)
    static unsigned int* d_sm_hist = nullptr;
    static uint32_t* d_go1 = nullptr; static uint32_t* d_stop0 = nullptr;
    RealArgs ra; ra.b0 = b0; ra.b1 = b1; ra.b2 = b2; ra.n4 = n4; ra.gm = gm; ra.blocks = blocks; ra.threads = threads;
    if (g_stressor_kind == SK_COPY || g_stressor_kind == SK_FMA) {
        if (!d_sm_hist) CK(cudaMalloc(&d_sm_hist, kSmHistN * sizeof(unsigned int)));
        ra.sm_hist = d_sm_hist;
    }
    if (g_stressor_kind == SK_CHASE_REAL) {
        if (!d_go1) { const uint32_t one = 1u, zero = 0u;
            CK(cudaMalloc(&d_go1, sizeof(uint32_t))); CK(cudaMemcpy(d_go1, &one, sizeof(uint32_t), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_stop0, sizeof(uint32_t))); CK(cudaMemcpy(d_stop0, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice)); }
        ra.chain = swc.d; ra.chain_n = (uint32_t)swc.n; ra.ts = rig.d_ts; ra.sink = rig.d_sink + 1;
        ra.stop0 = d_stop0; ra.go1 = d_go1;
    }

    // Prime, before the warm so it cannot disturb the victim's L2 state.
    k_gt_marker<<<1, 1, 0, s_stress>>>(g_markers_d, 0u);
    r7_launch_real(s_stress, ra);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s_stress));
    CK(cudaMemset(g_markers_d, 0, 2 * (size_t)g_stressor_max_launches * sizeof(unsigned long long)));
    if (ra.sm_hist) CK(cudaMemset(d_sm_hist, 0, kSmHistN * sizeof(unsigned int)));   // r7.3: count timed launches only

    static uint32_t* d_es = nullptr;
    if (!d_es) CK(cudaMalloc(&d_es, sizeof(uint32_t)));
    if (!skip_warm) {
        int wt = 256;
        int wb = std::min((int)((rig.victim.n/8+wt-1)/wt), g_topo.sm_count*4);
        k_warm<<<wb, wt>>>(rig.victim.d, rig.victim.n, d_es);
    }
    CK(cudaDeviceSynchronize());

    uint32_t* d_hlat; uint32_t* d_hsink; uint32_t* d_victim_smid;
    unsigned long long* d_gt_first; unsigned long long* d_gt_last;
    CK(cudaMalloc(&d_hlat,  n_hops * sizeof(uint32_t)));
    CK(cudaMalloc(&d_hsink, sizeof(uint32_t)));
    CK(cudaMalloc(&d_victim_smid, sizeof(uint32_t)));
    CK(cudaMalloc(&d_gt_first, sizeof(unsigned long long)));
    CK(cudaMalloc(&d_gt_last,  sizeof(unsigned long long)));

    cudaEvent_t ev_victim, ev_pre, ring[kStressorQueueDepth];
    CK(cudaEventCreateWithFlags(&ev_victim, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pre, cudaEventDisableTiming));
    for (auto& e : ring) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

    // Victim first. r7.3: k_concurrent_hops_rs (k_concurrent_hops + one residency store before its go-flag spin)
    // replaces the 1 ms sleep with a handshake: no aggressor is launched until the victim block has signalled.
    static unsigned long long* h_started = nullptr; static unsigned long long* d_started = nullptr;
    if (!h_started) {
        CK(cudaHostAlloc((void**)&h_started, sizeof(unsigned long long), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**)&d_started, h_started, 0));
    }
    *(volatile unsigned long long*)h_started = 0ull;
    *h_go = 0u;
    k_concurrent_hops_rs<<<1, 32, 0, s_victim>>>(
        rig.victim.d, (uint32_t)rig.victim.n,
        (uint32_t)n_hops, d_hlat, d_hsink, d_go, d_victim_smid, d_gt_first, d_gt_last, d_started);
    CK(cudaEventRecord(ev_victim, s_victim));
    {   // wait_started()'s polling (acquire fence + 100 us sleep), without its r6 "stressor" timeout message
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(kResidencyTimeoutMs);
        while (*(volatile unsigned long long*)h_started == 0ull && std::chrono::steady_clock::now() < dl) {
            std::atomic_thread_fence(std::memory_order_acquire);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    const unsigned long long v_started = *(volatile unsigned long long*)h_started;
    if (v_started == 0) {
        ++g_r7_resid_fails;
        printf("residency: FAIL (victim start stamp not seen within %d ms) level=%.4f MiB\n", kResidencyTimeoutMs, mb);
    }

    const int K = g_stressor_prelaunch;
    int launches = 0;
    bool go_set = false, go_timeout = false, victim_done = false;
    const auto go_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto set_go = [&]() { __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST); go_set = true; };
    auto try_set_go = [&]() {
        if (go_set) return;
        // ev_pre is recorded when launch K is enqueued; querying it before that would return success.
        if (launches >= K && r7_event_done(ev_pre)) set_go();
        else if (std::chrono::steady_clock::now() > go_deadline) { go_timeout = true; set_go(); }
    };
    if (K == 0) set_go();
    while (true) {
        if (go_set && r7_event_done(ev_victim)) { victim_done = true; break; }
        if (launches >= g_stressor_max_launches) break;
        if (launches >= kStressorQueueDepth) {   // throttle: wait for the launch kStressorQueueDepth back
            cudaEvent_t oldest = ring[launches % kStressorQueueDepth];
            while (!r7_event_done(oldest)) {
                try_set_go();
                if (go_set && r7_event_done(ev_victim)) { victim_done = true; break; }
            }
            if (victim_done) break;
        }
        k_gt_marker<<<1, 1, 0, s_stress>>>(g_markers_d, 2u * (uint32_t)launches);
        r7_launch_real(s_stress, ra);
        k_gt_marker<<<1, 1, 0, s_stress>>>(g_markers_d, 2u * (uint32_t)launches + 1u);
        CK(cudaEventRecord(ring[launches % kStressorQueueDepth], s_stress));
        ++launches;
        if (launches == K) CK(cudaEventRecord(ev_pre, s_stress));
        try_set_go();
    }
    if (!go_set) set_go();   // only if --stressor-max-launches < K: never leave the victim spinning
    CK(cudaStreamSynchronize(s_victim));
    CK(cudaStreamSynchronize(s_stress));
    {   // the polling above legitimately returns cudaErrorNotReady; anything else is a real launch error
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess && le != cudaErrorNotReady) CK(le);
    }

    std::vector<unsigned long long> mk(2 * (size_t)launches);
    if (launches > 0)
        CK(cudaMemcpy(mk.data(), g_markers_d, mk.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    uint32_t vsmid = 0; unsigned long long vf = 0, vl = 0;
    CK(cudaMemcpy(&vsmid, d_victim_smid, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&vf, d_gt_first, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&vl, d_gt_last,  sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    // Dose. A launch overlaps if [begin, end] intersects [victim_gt_first, victim_gt_last]. Launches on
    // one stream do not overlap each other, so the per-launch overlaps add up to the union.
    unsigned long long n_ovl = 0, ovl_ns = 0; size_t n_unwritten = 0;
    for (int i = 0; i < launches; ++i) {
        unsigned long long b = mk[2 * i], e = mk[2 * i + 1];
        if (b == 0 || e == 0) { ++n_unwritten; continue; }
        if (b <= vl && e >= vf) {
            ++n_ovl;
            unsigned long long lo = std::max(b, vf), hi = std::min(e, vl);
            ovl_ns += hi > lo ? hi - lo : 0;
        }
    }
    const double vwin = vl > vf ? (double)(vl - vf) : 0.0;
    printf("stressor_kind: %s prelaunch=%d launches=%d\n", r7_kind_name(g_stressor_kind), K, launches);
    printf("[dose] level=%.4f MiB  overlapping=%llu  overlap_ns=%llu  victim_window_ns=%.0f  overlap_frac=%.4f\n",
           mb, n_ovl, ovl_ns, vwin, vwin > 0 ? ovl_ns / vwin : 0.0);
    if (n_ovl == 0)
        printf("[dose] WARN: no stressor launch overlapped the victim window at %.4f MiB\n", mb);
    if (go_timeout)
        printf("[dose] WARN: launch %d did not complete within 2 s; go flag set by timeout at %.4f MiB\n", K, mb);
    if (!victim_done && launches >= g_stressor_max_launches)
        printf("[dose] WARN: --stressor-max-launches %d reached before the victim finished at %.4f MiB; "
               "the rest of the victim window ran unstressed\n", g_stressor_max_launches, mb);
    if (n_unwritten)
        printf("[dose] WARN: %zu launches have an unwritten marker at %.4f MiB\n", n_unwritten, mb);

    // r7.3 coverage of the victim window, largest uncovered gap, first-launch check and achieved GB/s, all
    // from the markers. ovl_ns above is the covered time (launches on one stream do not overlap each other).
    double max_gap_ns = 0.0, first_ratio = -1.0, med_gbps = -1.0, resid_lead_us = 0.0;
    const double covered = vwin > 0 ? (double)ovl_ns / vwin : 0.0;
    {
        unsigned long long cur = vf, first_b = 0;
        std::vector<double> dur;
        for (int i = 0; i < launches; ++i) {
            const unsigned long long b = mk[2 * i], e = mk[2 * i + 1];
            if (b == 0 || e < b) continue;
            if (!first_b) first_b = b;
            dur.push_back((double)(e - b));
            if (vwin <= 0 || e < vf || b > vl) continue;
            const unsigned long long lo = std::max(b, vf), hi = std::min(e, vl);
            if (lo > cur) max_gap_ns = std::max(max_gap_ns, (double)(lo - cur));
            cur = std::max(cur, hi);
        }
        if (vwin > 0 && vl > cur) max_gap_ns = std::max(max_gap_ns, (double)(vl - cur));
        if (!dur.empty()) {
            std::vector<double> sd(dur); std::sort(sd.begin(), sd.end());
            const double med = sd[sd.size() / 2];
            if (med > 0) { first_ratio = dur[0] / med; med_gbps = (bytes_read + bytes_written) / med; }   // B/ns = GB/s
        }
        if (v_started && first_b) resid_lead_us = ((double)first_b - (double)v_started) / 1000.0;   // > 0: victim first
    }
    if (vwin > 0) g_r7_cov_min = std::min(g_r7_cov_min, covered);
    printf("[cover] level=%.4f MiB  coverage=%.4f  max_gap_us=%.1f  launches=%d  overlapping=%llu  first_launch_ratio=%.2f%s"
           "  median_GBps=%.1f  residency=%s  resid_lead_us=%.1f\n", mb, covered, max_gap_ns / 1000.0, launches, n_ovl,
           first_ratio, first_ratio > 1.2 ? " FLAG(>1.2)" : "", med_gbps, v_started ? "ok" : "FAIL", resid_lead_us);
    std::vector<std::pair<uint32_t, uint32_t>> sm_counts; int on_victim = -1;
    if (ra.sm_hist) {   // r7.3 aggressor %smid census over the timed launches
        std::vector<unsigned int> hist(kSmHistN);
        CK(cudaMemcpy(hist.data(), d_sm_hist, kSmHistN * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < kSmHistN; ++i) if (hist[i]) sm_counts.push_back({(uint32_t)i, hist[i]});
        on_victim = (vsmid < (uint32_t)kSmHistN && hist[vsmid] > 0) ? 1 : 0;
        printf("[smids] level=%.4f MiB  aggressor SMs=%zu  victim SM %u shared: %s\n", mb, sm_counts.size(), vsmid,
               on_victim ? "YES" : "no");
    }

    if (log_out) {
        log_out->real_kind = true;   // stressor_rounds_* / stressor_ts_* are written as -1 by write_points_row_r7
        log_out->victim_smid = vsmid;
        log_out->victim_gt_first = vf;
        log_out->victim_gt_last = vl;
        log_out->stressor_base_ptr = (uintptr_t)b0;
        log_out->markers = mk;
        log_out->launches_overlapping = n_ovl;
        log_out->overlap_ns = ovl_ns;
        log_out->bytes_read = bytes_read;
        log_out->bytes_written = bytes_written;
        log_out->coverage = covered; log_out->max_gap_us = max_gap_ns / 1000.0;   // r7.3
        log_out->first_launch_ratio = first_ratio; log_out->median_gbps = med_gbps;
        log_out->residency_ok = v_started ? 1 : 0; log_out->resid_lead_us = resid_lead_us;
        log_out->sm_counts = sm_counts; log_out->on_victim_sm = on_victim;
    }

    for (auto& e : ring) cudaEventDestroy(e);
    cudaEventDestroy(ev_pre); cudaEventDestroy(ev_victim);
    CK(cudaStreamDestroy(s_stress));
    CK(cudaStreamDestroy(s_victim));
    cudaFree(b0); if (b1) cudaFree(b1); if (b2) cudaFree(b2);
    if (swc.d) cudaFree(swc.d);   // r7.3
    cudaFree(d_victim_smid); cudaFree(d_gt_first); cudaFree(d_gt_last);

    std::vector<uint32_t> h_hlat(n_hops);
    CK(cudaMemcpy(h_hlat.data(), d_hlat, n_hops * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_hlat); cudaFree(d_hsink);
    if (raw_out) *raw_out = h_hlat;
    {   // r7.3 clock check: sum of timed hop cycles over the victim's globaltimer window (cycles/ns -> MHz).
        // Lower than the SM clock by the per-hop overhead outside the clk_dep pair; compare across points.
        double cyc = 0.0; for (uint32_t c : h_hlat) cyc += c;
        const double eff = vwin > 0 ? cyc / vwin * 1000.0 : -1.0;
        printf("[clock] level=%.4f MiB  eff_clock_MHz=%.1f\n", mb, eff);
        if (log_out) log_out->eff_clock_mhz = eff;
    }

    // Same eviction rule as the chase path.
    const double thr = thr_override > 0.0 ? thr_override : (l2_lat + hbm_lat) / 2.0;
    std::vector<double> hv(h_hlat.begin(), h_hlat.end());
    size_t n_hbm = 0;
    for (double x : hv) if (x > thr) ++n_hbm;
    std::sort(hv.begin(), hv.end());
    return { hv[hv.size() / 2], (double)n_hbm / n_hops };
}

// evict_curve.csv for analyze_curve.py.  Opened once per S11.4b run; header comments carry
// l2_lat, hbm_lat and the partition-probe centroids.  Rows: label (floor|coarse), stressor_mb, hop, lat_cyc.
static FILE* g_evict_csv = nullptr;
// SM clock (Hz) measured at calibration in main().  Every sweep point is normalised to it.
static double g_cal_sm_hz = 0.0;
// rev17w: csv_name lets --w50-repeat write evict_curve_r<k>.csv per repeat without touching the
// default single-run name. repeat_idx < 0 (the base-file call site) keeps the original filename.
static void evict_csv_open(double cal_hz, double l2_lat, double hbm_lat, double thr_raw_floor,
                            int repeat_idx = -1) {
    std::string fname = (repeat_idx < 0) ? "evict_curve.csv" : fmt("evict_curve_r%d.csv", repeat_idx);
    std::string full = outpath(fname.c_str());
    g_evict_csv = fopen(full.c_str(), "w");
    if (!g_evict_csv) { perror(full.c_str()); return; }
    fprintf(g_evict_csv, "# cal_sm_clock=%.6g\n# l2_lat=%.6g\n# hbm_lat=%.6g\n# thr_adj_at_floor=%.6g\n",
            cal_hz, l2_lat, hbm_lat, thr_raw_floor);
    for (size_t k = 0; k < g_part_centroids.size(); ++k)
        fprintf(g_evict_csv, "# partition_c%zu=%.6g\n", k, g_part_centroids[k]);
    fprintf(g_evict_csv, "label,stressor_mb,hop,lat_cyc_raw,clock_raw,lat_cyc_adj\n");
}
// lat_cyc_adj = lat_cyc_raw * (cal / clock_raw): every row is expressed in calibration-clock cycles.
static void evict_csv_rows(const char* label, double mb, const std::vector<uint32_t>& raw,
                           double clock_raw_hz, double cal_hz) {
    if (!g_evict_csv) return;
    const double scale = cal_hz / clock_raw_hz;
    for (size_t h = 0; h < raw.size(); ++h)
        fprintf(g_evict_csv, "%s,%.4f,%zu,%u,%.6g,%.3f\n",
                label, mb, h, raw[h], clock_raw_hz, raw[h] * scale);
    fflush(g_evict_csv);
}

// ═════════════════════════════════════════════════════════════════════════════
// Section 11.4c  Pressure sweep (prereg_2_1b.md, FROZEN).  Rev 16.
// ═════════════════════════════════════════════════════════════════════════════

// S11.4b search as a callable function.  This is a COPY of the S11.4b logic (coarse bracket with
// early exit, then 5 independent bisections) without verdicts or cal output.  S11.4b in
// rho_confirm() is unchanged except for the floor probe.  The two must be kept in sync by hand.
struct BSResult {
    bool   ok;                      // false = coarse scan did not bracket
    double null_evict;              // eviction_rate at the floor probe
    double floor_mb;                // max(1 MiB, 0.05 x V)  (prereg_2_1b)
    double W_low, W_high, W_mid;    // MiB, from 5 independent bisections
};

static BSResult run_binary_search(Rig& rig, double l2_lat, double hbm_lat) {
    BSResult r{};
    const int n_hops = g_victim_hops;  // rev17w round 6: was hardcoded 4096, now --victim-hops (default 4096)
    const double V_mb = (double)rig.victim.n * sizeof(uint32_t) / (1<<20);
    r.floor_mb = std::max(1.0, V_mb * 0.05);
    const size_t fe = (size_t)(r.floor_mb * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
    r.null_evict = measure_eviction_rate(rig, fe, n_hops, l2_lat, hbm_lat).eviction_rate;

    static const double sweep_fracs[] = { 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 };
    double lo_mb = -1, hi_mb = -1;
    for (double frac : sweep_fracs) {
        size_t se = (size_t)((double)g_topo.l2_bytes * frac / sizeof(uint32_t)) & ~(size_t)7;
        double mb = se * sizeof(uint32_t) / 1048576.0;
        double er = measure_eviction_rate(rig, se, n_hops, l2_lat, hbm_lat).eviction_rate;
        if (er < 0.10) lo_mb = mb;
        if (er >= 0.10 && hi_mb < 0) { hi_mb = mb; break; }
    }
    if (lo_mb < 0 || hi_mb < 0) { r.ok = false; return r; }

    std::vector<double> w;
    for (int trial = 0; trial < 5; ++trial) {
        double bs_lo = lo_mb, bs_hi = hi_mb, w_this = hi_mb;
        for (int step = 0; step < 6; ++step) {
            double mid_mb = (bs_lo + bs_hi) / 2.0;
            size_t me = (size_t)(mid_mb * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
            double er = measure_eviction_rate(rig, me, n_hops, l2_lat, hbm_lat).eviction_rate;
            if (er < 0.10) bs_lo = mid_mb;
            else { bs_hi = mid_mb; w_this = mid_mb; }
        }
        w.push_back(w_this);
    }
    r.W_low  = *std::min_element(w.begin(), w.end());
    r.W_high = *std::max_element(w.begin(), w.end());
    r.W_mid  = (r.W_low + r.W_high) / 2.0;
    r.ok = true;
    return r;
}

// Per level, in prereg order: pressure preconditioning -> victim warm -> S11.3 -> search.
// Classification (prereg_2_1b): S11.3_FAIL, then CENSORED (P > L2 - V - floor), then ABORTED
// (null > 0.05, or coarse scan did not bracket), then VALID.  Every level is written to the cal
// JSON; nothing is dropped.  The regression and censoring-onset test are in analyze_2_1b.py.
static void pressure_sweep() {
    printf("\n=== Section 11.4c PRESSURE SWEEP (prereg_2_1b) ===\n");
    if (g_topo.l2_lat <= 0.0 || g_topo.hbm_lat < 2.0 * g_topo.l2_lat) {
        printf("  SKIPPED: latency reference unset or < 2x separated\n");
        return;
    }
    static const double levels_mb[] = { 0.0, 5.0, 10.0, 20.0, 30.0, 40.0 };   // prereg_2_1b
    const int NL = 6;
    const double L2_mb = (double)g_topo.l2_bytes / (1<<20);
    const double V_mb  = (double)g_topo.victim_elems * sizeof(uint32_t) / (1<<20);
    const double floor_mb = std::max(1.0, V_mb * 0.05);                         // prereg_2_1b
    cal_f64("press_V_mb",     V_mb);
    cal_f64("press_L2_mb",    L2_mb);
    cal_f64("press_floor_mb", floor_mb);
    cal_i64("press_n",        NL);

    for (int i = 0; i < NL; ++i) {
        const double P = levels_mb[i];

        // (1) finite preconditioning: own stream, stream-only sync, 10 ms settle.
        uint32_t* pbuf = nullptr;
        uint32_t* psink = nullptr;
        if (P > 0.0) {
            const size_t pe = (size_t)(P * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
            CK(cudaMalloc(&pbuf, pe * sizeof(uint32_t)));
            CK(cudaMemset(pbuf, 0, pe * sizeof(uint32_t)));
            CK(cudaMalloc(&psink, sizeof(uint32_t)));
            cudaStream_t s_bg;
            CK(cudaStreamCreate(&s_bg));
            const int th = 256;
            const int bl = std::min((int)((pe + th - 1) / th), g_topo.sm_count * 4);
            k_pressure<<<bl, th, 0, s_bg>>>(pbuf, (uint32_t)pe, psink);
            CK(cudaStreamSynchronize(s_bg));
            CK(cudaStreamDestroy(s_bg));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        // (2) victim warm and S11.3 gate.  emit_gate=false: the sweep records, it does not add verdicts.
        Rig rig = make_rig();
        bool warm_ok = false;
        Stat ws = run_warm(rig, warm_ok, /*emit_gate=*/false);

        // (3) search and classification
        BSResult bs{};
        const char* status;
        if (!warm_ok)                                  status = "S11.3_FAIL";
        else {
            bs = run_binary_search(rig, g_topo.l2_lat, g_topo.hbm_lat);
            if (P > L2_mb - V_mb - floor_mb)           status = "CENSORED";
            else if (!bs.ok || bs.null_evict > 0.05)   status = "ABORTED";
            else                                       status = "VALID";
        }

        // (4) record every level
        cal_f64(fmt("press_%d_mb", i).c_str(),       P);
        cal_f64(fmt("press_%d_warm_p50", i).c_str(), ws.p50);
        cal_str(fmt("press_%d_status", i).c_str(),   status);
        cal_f64(fmt("press_%d_floor", i).c_str(),    floor_mb);
        if (warm_ok) {
            cal_f64(fmt("press_%d_null", i).c_str(), bs.null_evict);
            if (bs.ok) {
                cal_f64(fmt("press_%d_W_low", i).c_str(),  bs.W_low);
                cal_f64(fmt("press_%d_W_high", i).c_str(), bs.W_high);
                cal_f64(fmt("press_%d_W_mid", i).c_str(),  bs.W_mid);
            }
        }
        printf("  P=%5.1f MiB  status=%-10s  warm_p50=%5.0f  null=%.3f  W_mid=%.2f\n",
               P, status, ws.p50, bs.null_evict, bs.ok ? bs.W_mid : -1.0);
        cal_write(false);

        // (5) teardown, then start the next level from a known L2 state
        free_rig(rig);
        if (pbuf) { CK(cudaFree(pbuf)); CK(cudaFree(psink)); }
        l2_flush();
    }
    printf("Section 11.4c done: %d levels recorded to the cal JSON (press_<i>_*).  Evaluated by analyze_2_1b.py.\n", NL);
}

static void rho_confirm() {
    int n_rep    = 4;

    std::vector<double> solo_lats, coex_lats;

    for (int rep = 0; rep < n_rep; ++rep) {
        Rig rig = make_rig();

        Stat solo = run_solo(rig);
        Stat coex = run_conc(rig);
        solo_lats.push_back(solo.p50);
        coex_lats.push_back(coex.p50);

        printf("[RHO]  rep=%d  solo=%5.0f  coex=%5.0f  delta=%+5.0f cyc  (%.1f%%)\n",
               rep, solo.p50, coex.p50, coex.p50 - solo.p50,
               100.0 * (coex.p50 - solo.p50) / solo.p50);
        free_rig(rig);
    }

    Stat ss = Stat::compute(solo_lats);
    Stat cs = Stat::compute(coex_lats);
    double delta = cs.p50 - ss.p50;
    double rel   = (ss.p50 > 0) ? delta / ss.p50 : 0;

    printf("[RHO]  SUMMARY  solo=%.0f  coex=%.0f  delta=%.0f cyc  (%.1f%%)\n",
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
    Rig warm_rig = make_rig(g_w50_log, /*w50_victim=*/true);   // r7: w50_victim is a no-op without --chain-seed

    printf("\n=== WARM BASELINE ===\n");
    bool warm_ok = false;
    // emit_gate=false on every attempt: S11.3 is emitted once, after the retry loop, on the final value.
    Stat warm_solo = run_warm(warm_rig, warm_ok, /*emit_gate=*/false);
    printf("warm_solo p50 = %.0f cyc  (%.1f ns)\n",
           warm_solo.p50, warm_solo.p50 / g_ghz);
    if (warm_solo.p50 > 400.0) {
        // [Rev15] Retry discriminant.  Recovery on retry = timing race; no recovery = sustained
        // external load.  The first attempt is logged too.  The final p50 is the first attempt
        // that passed, so the reported warm baseline is a selected value; the attempts in the JSON
        // are the unselected record and must be cited alongside it.
        cal_f64("warm_attempt_0_p50", warm_solo.p50);
        printf("  warm residency miss (%.0f cyc); retrying...\n", warm_solo.p50);
        for (int t = 0; t < 3 && warm_solo.p50 > 400.0; ++t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500 * (1 << t)));  // 500, 1000, 2000 ms
            warm_solo = run_warm(warm_rig, warm_ok, /*emit_gate=*/false);
            printf("  warm retry %d: p50 = %.0f cyc\n", t + 1, warm_solo.p50);
            cal_f64(fmt("warm_retry_%d_p50", t + 1).c_str(), warm_solo.p50);
        }
        if (warm_solo.p50 <= 400.0)
            printf("  warm residency recovered on retry\n");
        else
            printf("  warm residency not recovered after 3 retries — GPU L2 appears continuously loaded\n");
    }
    cal_f64("warm_solo_p50_cyc", warm_solo.p50);
    if (warm_ok)
        push_verdict("S11.3", "Warm L2 residency", PASS,
            fmt("warm p50 = %.0f cyc (<= 400)", warm_solo.p50));
    else
        push_verdict("S11.3", "Warm L2 residency", FAIL,
            fmt("warm p50 = %.0f cyc (> 400): victim not resident in L2 after warm; "
                "positive control needed", warm_solo.p50));

    // Partition probe on the actual warm victim array (not a fresh array).
    // Closes the question of whether warm_solo=327 reflects the expected
    // near/far partition mixture or partial eviction.
    {
        const uint32_t hops = 4096;
        uint32_t* d_pp_lat;  uint32_t* d_pp_sink;
        CK(cudaMalloc(&d_pp_lat,  hops * sizeof(uint32_t)));
        CK(cudaMalloc(&d_pp_sink, sizeof(uint32_t)));
        // Warm the victim first (it may have been partially evicted by
        // the null control run above).
        static uint32_t* d_pp_wsink = nullptr;
        if (!d_pp_wsink) CK(cudaMalloc(&d_pp_wsink, sizeof(uint32_t)));
        int wt2 = 256;
        int wb2 = std::min((int)((warm_rig.victim.n/8+wt2-1)/wt2),
                           g_topo.sm_count*4);
        k_warm<<<wb2, wt2>>>(warm_rig.victim.d, warm_rig.victim.n, d_pp_wsink);
        CK(cudaDeviceSynchronize());
        k_partition_hops<<<1,32>>>(warm_rig.victim.d,
                                   (uint32_t)warm_rig.victim.n,
                                   hops, d_pp_lat, d_pp_sink);
        CK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_pp(hops);
        CK(cudaMemcpy(h_pp.data(), d_pp_lat,
                      hops*sizeof(uint32_t), cudaMemcpyDeviceToHost));
        cudaFree(d_pp_lat); cudaFree(d_pp_sink);
        std::vector<double> pp_v(h_pp.begin(), h_pp.end());
        double pp_c0, pp_c1; size_t pp_n0, pp_n1;
        kmeans2(pp_v, pp_c0, pp_c1, pp_n0, pp_n1);
        // Degenerate k-means: a cluster with almost no samples is a min/max seeding artifact,
        // not a partition.  Report the dominant cluster only.
        bool pp_degenerate = (pp_n0 < 50 || pp_n1 < 50);
        if (pp_degenerate) {
            double dominant_cyc = (pp_n0 >= pp_n1) ? pp_c0 : pp_c1;
            size_t dominant_n   = std::max(pp_n0, pp_n1);
            printf("Partition probe (warm_rig.victim): near-unimodal "
                   "(dominant=%.0f cyc, %zu/%u hops)  warm_solo=%.0f\n",
                   dominant_cyc, dominant_n, hops, warm_solo.p50);
            cal_f64("warm_victim_partition_near_cyc",  dominant_cyc);
            cal_f64("warm_victim_partition_far_cyc",   dominant_cyc);
            cal_f64("warm_victim_partition_near_frac",
                    (double)dominant_n / hops);
            cal_f64("warm_victim_expected_mix_cyc",    dominant_cyc);
            cal_f64("warm_victim_partition_gap_cyc",
                    warm_solo.p50 - dominant_cyc);
            push_verdict("S11.6", "Warm victim partition bias",
                (std::fabs(warm_solo.p50 - dominant_cyc) <= 15.0)
                    ? PASS : WARN,
                fmt("near-unimodal: dominant=%.0f cyc  warm_solo=%.0f"
                    "  gap=%.0f", dominant_cyc, warm_solo.p50,
                    warm_solo.p50 - dominant_cyc));
        } else {
            double expected_mix = pp_n0/(double)hops*pp_c0
                                + pp_n1/(double)hops*pp_c1;
            printf("Partition probe (warm_rig.victim): "
                   "near=%.0f cyc (%zu)  far=%.0f cyc (%zu)  "
                   "expected_mix=%.0f  warm_solo=%.0f\n",
                   pp_c0, pp_n0, pp_c1, pp_n1,
                   expected_mix, warm_solo.p50);
            cal_f64("warm_victim_partition_near_cyc",  pp_c0);
            cal_f64("warm_victim_partition_far_cyc",   pp_c1);
            cal_f64("warm_victim_partition_near_frac", (double)pp_n0/hops);
            cal_f64("warm_victim_expected_mix_cyc",    expected_mix);
            cal_f64("warm_victim_partition_gap_cyc",
                    warm_solo.p50 - expected_mix);
            push_verdict("S11.6", "Warm victim partition bias",
                (std::fabs(warm_solo.p50 - expected_mix) <= 15.0)
                    ? PASS : WARN,
                fmt("warm_solo=%.0f  expected_mix=%.0f  gap=%.0f cyc",
                    warm_solo.p50, expected_mix,
                    warm_solo.p50 - expected_mix));
        }
    }

    // Null control: a second warm victim on a fresh array, no stressor.  The spread
    // between the two warm-solo runs is the noise floor for the warm delta.
    // Flush L2 before null control so the null array gets a clean
    // start and doesn't compete with warm victim's residual lines.
    // Null array stays at victim_elems (20MB) for a like-for-like
    // noise floor measurement. Without the flush, two 20MB arrays
    // compete in a 52.4MB set-associative cache and the null array
    // is evicted, producing a false HBM reading.
    l2_flush();
    Rig null_rig = make_rig();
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
    Stat warm_coex = run_warm_conc(warm_rig, warm_rig.stressor, true, &warm_gate, 0, 1.0f);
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
    // ---------------- stressor-size sweep (S11.4) ----------------
    // Maps interference against stressor working-set size.  Linear sweep first; a binary
    // search for the exact cliff is the follow-up.  The 50-cyc threshold sits between the
    // L2 noise floor (null control, +1 cyc) and full eviction (~366 cyc).
    // Each point: l2_flush(), then warm, then concurrent stressor (order matters: flush first).
    static const double stressor_fracs[] = { 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 };
    printf("[S11.4]  %-6s  %-12s  %-8s  %-9s  %-8s\n",
           "frac", "stressor_MB", "coex_p50", "delta_cyc", "delta_pct");
    double sweep_cliff = -1.0;
    for (double frac : stressor_fracs) {
        size_t sweep_elems = (size_t)((double)g_topo.l2_bytes * frac / sizeof(uint32_t)) & ~(size_t)7;
        ChaseArr sw = chase_fill(sweep_elems);
        l2_flush();
        OverlapGate sg{};
        Stat c = run_warm_conc(warm_rig, sw, true, &sg, 0, 1.0f);
        cudaFree(sw.d);
        double d = c.p50 - warm_solo.p50;
        printf("[S11.4]  %-6.2f  %-12.1f  %-8.0f  %-9.0f  %-7.1f%%\n",
               frac, sweep_elems * 4.0 / 1048576.0, c.p50, d, 100.0 * d / warm_solo.p50);
        if (sweep_cliff < 0 && d > 50.0) sweep_cliff = frac;
    }
    if (sweep_cliff > 0) {
        push_verdict("S11.4", "Eviction cliff (stressor sweep)", PASS,
            fmt("eviction_cliff_stressor = %.2f x L2 (first delta > 50 cyc)", sweep_cliff));
        cal_f64("eviction_cliff_stressor_x_l2", sweep_cliff);
    } else {
        push_verdict("S11.4", "Eviction cliff (stressor sweep)", WARN,
            "no stressor up to 2x L2 produced delta > 50 cyc");
    }

    // ── S11.4b: binary search + eviction rate ────────────────
    // Find W_interference: the stressor WS at which eviction_rate first crosses 0.10.
    //
    // CRITERION: eviction_rate > 0.10, NOT p50 midpoint.
    // p50 is bimodal at the cliff: 50% L2-hit hops (~291 cyc) + 50% HBM-miss hops (~691 cyc)
    // average to a midpoint whose mode depends on PLRU set-conflict outcomes that vary
    // run-to-run. NOT monotone → binary search on p50 converges to a different point each run.
    // eviction_rate counts discrete HBM-regime events (hop latency > (L2+HBM)/2).
    // Each hop is either evicted or it is not. Counting is monotone in stressor WS.
    // NOT k-means for the eviction criterion: k-means on a clean L2-only run splits L2 noise
    // into two near clusters and reports ~50% eviction because the upper cluster is always
    // closer to the HBM centroid. See measure_eviction_rate() comment above re: threshold 491.
    // NOT threshold 0.50: finds the halfway point, not the onset. We want onset.
    // NOT threshold 0.02: PLRU set-conflict noise on a clean run reaches ~0.02 max.
    // 0.10 sits above all noise, below the first reliable HBM signal.
    //
    // OUTPUT: [W_low, W_high] across 5 independent binary searches.
    // NOT a point estimate: PLRU near the cliff is stochastic; one search converges to
    // wherever noise pushed it. 5 searches give the range, which IS the measurement.
    // The range width = the PLRU set-conflict uncertainty band for this hardware.
    // NOT 10 searches: 5 × 6 steps × ~5 min = 150 min; beyond 5 the marginal information
    // on range width is small vs. the time cost.
    // [Rev15] Skip also when the reference does not separate the regimes (hbm < 2x l2).  Before
    // Rev15 this only checked for zero, so a WARNed S_LAT.1 reference still ran S11.4b.
    if (g_topo.l2_lat <= 0.0 || g_topo.hbm_lat < 2.0 * g_topo.l2_lat) {
        push_verdict("S11.4b", "W_interference binary search", WARN,
            "latency reference unset or < 2x separated (see S_LAT.1) — S11.4b skipped");
    } else {
        // DECISION: l2_lat and hbm_lat come from g_topo, measured this run (or loaded from
        // --cal-input under --no-ladder), NOT literals.  CORRECT because the threshold
        // thr = (l2_lat + hbm_lat)/2 must split hops against THIS device's two regimes; the
        // Rev12 literals 291/691 are one GPU at one thermal state.
        // ALTERNATIVES REJECTED: hardcoded 291/691 (not reproducible from the output JSON);
        // HBM datasheet latency (controller-side figure, not thread-observed latency).
        // SOURCE: ladder() 1 MB p50 (l2_lat); measure_hbm_latency() cold 2xL2 chase (hbm_lat).
        const double l2_lat  = g_topo.l2_lat;
        const double hbm_lat = g_topo.hbm_lat;
        // p50_threshold kept for reference only — NOT used as criterion
        const double p50_threshold = (l2_lat + hbm_lat) / 2.0;
        const double victim_mb = (double)warm_rig.victim.n * sizeof(uint32_t) / (1<<20);
        const int n_hops = g_victim_hops;  // rev17w round 6: was hardcoded 4096, now --victim-hops (default 4096)

        // COARSE SCAN: sweep_fracs reused, NOT a hardcoded 13→27 MB array.
        // NOT hardcoded MB array: sweep_fracs reuses existing frac→elems calculation,
        // avoiding a unit conversion that could drift across architectures (A100 L2=40MB,
        // H100 L2=52.4MB). Fractions are portable; MB values are not.
        // With early-exit below, Rev12's known bracket [0.25, 0.50]xL2 means this loop
        // terminates after 3 iterations: 0.1x(clean), 0.25x(clean), 0.50x(cliff→break).
        // Cost: 3 measurements, ~15 min. NOT running all 7: fracs beyond the cliff add
        // 4 measurements (~20 min) with no new information — bracket is already found.
        static const double sweep_fracs[] =
            { 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.75, 1.0, 1.5, 2.0 };

        printf("\nS11.4b binary search for W_interference\n");
        printf("  eviction criterion: eviction_rate >= 0.10  "
               "(p50_threshold=%.0f cyc shown for reference only, NOT used)\n",
               p50_threshold);
        printf("  victim = %.1f MB\n", victim_mb);

        // COARSE BRACKET
        double lo_mb = -1, hi_mb = -1;
        // [Rev16] Null control = floor probe, max(1 MiB, 0.05 x V) (prereg_2_1b).  Measured before the
        // coarse scan.  Rev 15 used the 0.1xL2 coarse point, so Rev 15 and Rev 16 nulls are NOT comparable.
        const double floor_mb = std::max(1.0, victim_mb * 0.05);
        const size_t floor_elems = (size_t)(floor_mb * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
        // Clock normalisation.  Latencies are SM cycles, so a point sampled at a lower SM clock has
        // fewer cycles per nanosecond.  thr_raw = thr_nominal * (sweep_hz / cal_hz) puts the threshold
        // in the raw cycle units of that point, which is equivalent to comparing
        // lat_adj = lat_raw * (cal_hz / sweep_hz) against thr_nominal.
        // NOTE: the spec wrote thr_adj = thr * (cal/sweep), which has the opposite direction.
        const double thr_nominal = (l2_lat + hbm_lat) / 2.0;
        const double sweep_hz_floor = host_read_sm_clock();
        const double thr_raw_floor = thr_nominal * (sweep_hz_floor / g_cal_sm_hz);
        printf("[sweep] SM clock %.1f MHz; ratio cal/sweep = %.4f; thr_raw = %.1f cyc (nominal %.1f)\n",
               sweep_hz_floor / 1e6, g_cal_sm_hz / sweep_hz_floor, thr_raw_floor, thr_nominal);
        // rev17w: --w50-log opens points.tsv once, here, before the (possibly repeated) coarse
        // scan; the header is written once regardless of repeat count.
        if (g_w50_log && !g_points_tsv) {
            std::string pfull = outpath("points.tsv");
            g_points_tsv = fopen(pfull.c_str(), "w");
            if (!g_points_tsv) { perror(pfull.c_str()); }
            else fprintf(g_points_tsv,
                "rep\tpoint_idx\tlabel\tstressor_mb\tvictim_smid\tstressor_smids_file\t"
                "stressor_rounds_total\trounds_block_min\trounds_block_median\trounds_block_max\t"
                "n_distinct_stressor_sms\t"
                "stressor_ts_min\tstressor_ts_max\tvictim_gt_first\tvictim_gt_last\t"
                "start_offset_ns\toverlap_frac\t"
                "victim_base_ptr\tstressor_base_ptr\tthr_raw\tsweep_hz\twall_s\t"
                "sched_cpu\tcpu_numa_node\tstop_page_numa_node\tnull_evict\t"
                "q1_evict_frac\tq2_evict_frac\tq3_evict_frac\tq4_evict_frac\n");
        }
        // rev17w: --w50-log also writes the host-replica of the victim's visited index sequence
        // once (it does not vary across repeats unless --w50-realloc changes the chain, in which
        // case a fresh copy is written per repeat with a repeat-numbered filename).
        auto write_path_for_rep = [&](int rep_idx) {
            if (!g_w50_log) return;
            std::string fn = (g_w50_repeat_n <= 1) ? "victim_path.u32" : fmt("victim_path_r%d.u32", rep_idx);
            write_victim_path(warm_rig.victim, 4096, fn.c_str());
            if (g_victim_xor_kb > 0) {   // r7.2 1B: victim_path.u32 above is physical; the logical walk goes here
                ChaseArr lg{}; lg.n = g_victim_logical_chain.size(); lg.h_chain = g_victim_logical_chain;
                std::string fl = (g_w50_repeat_n <= 1) ? "victim_path_logical.u32" : fmt("victim_path_logical_r%d.u32", rep_idx);
                write_victim_path(lg, 4096, fl.c_str());
            }
        };

        // rev17w: --w50-repeat N runs this entire coarse scan N times on warm_rig; with
        // --w50-realloc, warm_rig's victim+stressor buffers are freed and remade between repeats
        // (logging each repeat's fresh victim_base_ptr), and the new victim is re-warmed before
        // its own coarse scan starts (make_rig() does not warm; the re-warm is required for the
        // repeat to measure the same thing the first pass did -- it is NOT part of any timed
        // region, exactly like the original warm-up call this mirrors). g_w50_repeat_n defaults
        // to 1, so the base-file call runs this block exactly once, unchanged.
        for (int rep = 0; rep < g_w50_repeat_n; ++rep) {
            if (rep > 0 && g_w50_realloc) {
                free_rig(warm_rig);
                warm_rig = make_rig(g_w50_log, /*w50_victim=*/true);
                static uint32_t* d_rewarm_sink = nullptr;
                if (!d_rewarm_sink) CK(cudaMalloc(&d_rewarm_sink, sizeof(uint32_t)));
                int wt3 = 256;
                int wb3 = std::min((int)((warm_rig.victim.n / 8 + wt3 - 1) / wt3), g_topo.sm_count * 4);
                k_warm<<<wb3, wt3>>>(warm_rig.victim.d, warm_rig.victim.n, d_rewarm_sink);
                CK(cudaDeviceSynchronize());
                printf("[w50-repeat] rep=%d realloc: new victim_base_ptr=%p\n", rep, (void*)warm_rig.victim.d);
            }
            write_path_for_rep(rep);

            evict_csv_open(g_cal_sm_hz, l2_lat, hbm_lat, thr_raw_floor, g_w50_repeat_n > 1 ? rep : -1);
            std::vector<uint32_t> floor_raw;
            EvictPointLog floor_log;
            auto t_floor0 = section_t0();
            const double null_evict = measure_eviction_rate(warm_rig, floor_elems, n_hops, l2_lat, hbm_lat,
                                                            &floor_raw, thr_raw_floor,
                                                            g_w50_log ? &floor_log : nullptr).eviction_rate;
            double floor_wall_s = std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - t_floor0).count();
            evict_csv_rows("floor", floor_mb, floor_raw, sweep_hz_floor, g_cal_sm_hz);

            // FIX (round 5, E2): recorded per repeat, here, inside the loop where null_evict is
            // actually in scope -- base's single call and this block were at the same scope; the
            // repeat loop wrapped the computation but the recording code was left outside it
            // (a compile error) and, independent of that, the old single-key recording would have
            // silently kept only the LAST repeat's value under the one unsuffixed key.
            // "null_eviction_rate_floor" (unsuffixed) is written ONLY on rep 0, so the default
            // path (g_w50_repeat_n == 1) writes exactly the one key base writes, same value.
            // Every repeat, including rep 0, additionally gets its own suffixed key, so no
            // repeat's floor-null value is ever lost to being overwritten by a later repeat's.
            if (rep == 0) cal_f64("null_eviction_rate_floor", null_evict);
            cal_f64(fmt("null_eviction_rate_floor_r%d", rep).c_str(), null_evict);
            bool null_warn = (null_evict < 0.0 || null_evict >= 0.10);
            if (rep == 0) {
                // Only rep 0 pushes to g_verdicts: base pushes exactly one S11.4b.null verdict,
                // and final_report()'s FAIL/WARN/PASS tally must not be multiplied by repeat count.
                if (null_warn)
                    push_verdict("S11.4b.null", "Eviction null control", WARN,
                        fmt("null eviction_rate=%.3f at floor probe is not below 0.10 — threshold is inside "
                            "measured noise; W_interference is not trustworthy on this run", null_evict));
                else
                    push_verdict("S11.4b.null", "Eviction null control", PASS,
                        fmt("null eviction_rate=%.3f at floor probe (< 0.10 threshold)", null_evict));
            } else {
                // Later repeats: printed, not pushed to the verdict tally (see above).
                printf("[w50-repeat] rep=%d null_evict=%.3f%s\n", rep, null_evict,
                       null_warn ? "  WARN: >= 0.10, inside noise for this repeat" : "");
            }

            if (g_w50_log && g_points_tsv) {
                write_smids_sidefile(floor_log.stressor_smids, rep, -1);
                std::string smids_file = fmt("smids_r%d_%d.txt", rep, -1);
                int cpu_f; int cpu_node_f = numa_node_of_current_cpu(cpu_f);
                int stop_node_f = numa_node_of_address((void*)warm_rig.d_stop);
                MinMedMax rb_f = min_med_max_u64(floor_log.stressor_rounds_per_block);
                int n_distinct_f = n_distinct_u32(floor_log.stressor_smids);
                DerivedTiming dt_f = compute_derived_timing(floor_log.victim_gt_first, floor_log.victim_gt_last,
                                                            floor_log.stressor_ts_min, floor_log.stressor_ts_max);
                double q4_f[4]; quartile_evict_fracs(floor_raw, thr_raw_floor, q4_f);
                if (g_stressor_kind != SK_CHASE)   // r7 B5: same row, -1 for the stressor-side fields
                    write_points_row_r7(rep, -1, "floor", floor_mb, floor_log, floor_raw, thr_raw_floor,
                                        sweep_hz_floor, floor_wall_s, warm_rig, fmt("%.6f", null_evict));
                else
                fprintf(g_points_tsv,
                    "%d\t%d\tfloor\t%.4f\t%u\t%s\t%llu\t%.1f\t%.1f\t%.1f\t%d\t"
                    "%llu\t%llu\t%llu\t%llu\t%lld\t%.4f\t"
                    "%p\t%p\t%.1f\t%.6g\t%.6f\t"
                    "%d\t%d\t%d\t%.6f\t"
                    "%.4f\t%.4f\t%.4f\t%.4f\n",
                    rep, -1, floor_mb, floor_log.victim_smid, smids_file.c_str(),
                    floor_log.stressor_rounds_total, rb_f.lo, rb_f.med, rb_f.hi, n_distinct_f,
                    floor_log.stressor_ts_min, floor_log.stressor_ts_max,
                    floor_log.victim_gt_first, floor_log.victim_gt_last,
                    dt_f.start_offset_ns, dt_f.overlap_frac,
                    (void*)warm_rig.victim.d, (void*)floor_log.stressor_base_ptr,
                    thr_raw_floor, sweep_hz_floor, floor_wall_s,
                    cpu_f, cpu_node_f, stop_node_f, null_evict,
                    q4_f[0], q4_f[1], q4_f[2], q4_f[3]);
                write_variant_sidefiles(floor_log, rep, -1, floor_mb);   // r7: no-op without B3/B5
            }
            // rev17w round 6, STEP 3: accumulated across this repeat's 13 coarse points, used
            // after the loop to report W50 three ways (whole-window, Q1, Q3-Q4 plateau).
            std::vector<double> coarse_mb_v, coarse_thr_v;
            std::vector<std::vector<uint32_t>> coarse_raw_v;

            // r7 B2 --dup-first-level: the first coarse level once more, immediately before its regular
            // point. Labelled 0.01 MiB below the level (evict_curve label coarse_2.49, stressor_mb 2.4900;
            // points.tsv point_idx -2) so keys on (label prefix, float(stressor_mb)) keep it apart from
            // the regular 2.50 point. It is kept out of the W50-3way arrays and the rep-0 bracket. Its
            // stressor chain is one more chase_fill, so later points' chains differ from w6's unless
            // --stressor-seed is given (then they come from the private stressor stream anyway).
            if (g_dup_first_level) {
                size_t se_d = (size_t)((double)g_topo.l2_bytes * sweep_fracs[0] / sizeof(uint32_t)) & ~(size_t)7;
                double mb_d = se_d * sizeof(uint32_t) / 1048576.0;
                double mb_lab = mb_d - 0.01;
                const double sweep_hz_d = host_read_sm_clock();
                const double thr_raw_d = thr_nominal * (sweep_hz_d / g_cal_sm_hz);
                std::vector<uint32_t> raw_d;
                EvictPointLog log_d;
                auto t_d0 = section_t0();
                EvictPoint ep_d = measure_eviction_rate(warm_rig, se_d, n_hops, l2_lat, hbm_lat, &raw_d, thr_raw_d,
                                                        g_w50_log ? &log_d : nullptr);
                double wall_d = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t_d0).count();
                evict_csv_rows(fmt("coarse_%.2f", mb_lab).c_str(), mb_lab, raw_d, sweep_hz_d, g_cal_sm_hz);
                printf("[dup-first] %5.2f MB (label %.2f)  p50=%5.0f  evict=%5.3f  thr_raw=%5.0f\n",
                       mb_d, mb_lab, ep_d.p50_cyc, ep_d.eviction_rate, thr_raw_d);
                if (g_w50_log && g_points_tsv) {
                    write_smids_sidefile(log_d.stressor_smids, rep, -2);
                    write_points_row_r7(rep, -2, "coarse", mb_lab, log_d, raw_d, thr_raw_d, sweep_hz_d, wall_d,
                                        warm_rig, "");
                    write_variant_sidefiles(log_d, rep, -2, mb_lab);
                }
            }

            for (int i = 0; i < 13; ++i) {
                double frac = sweep_fracs[i];
                size_t se = (size_t)((double)g_topo.l2_bytes * frac / sizeof(uint32_t)) & ~(size_t)7;
                double mb = se * sizeof(uint32_t) / 1048576.0;
                const double sweep_hz = host_read_sm_clock();
                const double thr_raw = thr_nominal * (sweep_hz / g_cal_sm_hz);
                printf("[sweep] SM clock %.1f MHz; ratio cal/sweep = %.4f; thr_raw = %.1f cyc\n",
                       sweep_hz / 1e6, g_cal_sm_hz / sweep_hz, thr_raw);
                std::vector<uint32_t> raw;
                EvictPointLog pt_log;
                auto t_pt0 = section_t0();
                EvictPoint ep = measure_eviction_rate(warm_rig, se, n_hops, l2_lat, hbm_lat, &raw, thr_raw,
                                                      g_w50_log ? &pt_log : nullptr,
                                                      /*r7 skip_warm=*/i == 0 && g_dup_skip_warm);
                double pt_wall_s = std::chrono::duration<double>(
                    std::chrono::high_resolution_clock::now() - t_pt0).count();
                evict_csv_rows(fmt("coarse_%.2f", mb).c_str(), mb, raw, sweep_hz, g_cal_sm_hz);
                printf("[S11.4b]  %5.1f MB  p50=%5.0f  evict=%5.3f  thr_raw=%5.0f  %s\n",
                       mb, ep.p50_cyc, ep.eviction_rate, thr_raw,
                       hi_mb < 0 ? (ep.eviction_rate >= 0.10 ? "HI" : "lo") : "post-bracket");
                coarse_mb_v.push_back(mb); coarse_thr_v.push_back(thr_raw); coarse_raw_v.push_back(raw);
                if (g_w50_log && g_points_tsv) {
                    write_smids_sidefile(pt_log.stressor_smids, rep, i);
                    std::string smids_file = fmt("smids_r%d_%d.txt", rep, i);
                    int cpu_p; int cpu_node_p = numa_node_of_current_cpu(cpu_p);
                    int stop_node_p = numa_node_of_address((void*)warm_rig.d_stop);
                    MinMedMax rb_p = min_med_max_u64(pt_log.stressor_rounds_per_block);
                    int n_distinct_p = n_distinct_u32(pt_log.stressor_smids);
                    DerivedTiming dt_p = compute_derived_timing(pt_log.victim_gt_first, pt_log.victim_gt_last,
                                                                pt_log.stressor_ts_min, pt_log.stressor_ts_max);
                    double q4_p[4]; quartile_evict_fracs(raw, thr_raw, q4_p);
                    if (g_stressor_kind != SK_CHASE)   // r7 B5: same row, -1 for the stressor-side fields
                        write_points_row_r7(rep, i, "coarse", mb, pt_log, raw, thr_raw, sweep_hz, pt_wall_s,
                                            warm_rig, "");
                    else
                    fprintf(g_points_tsv,
                        "%d\t%d\tcoarse\t%.4f\t%u\t%s\t%llu\t%.1f\t%.1f\t%.1f\t%d\t"
                        "%llu\t%llu\t%llu\t%llu\t%lld\t%.4f\t"
                        "%p\t%p\t%.1f\t%.6g\t%.6f\t"
                        "%d\t%d\t%d\t\t"  // trailing empty field: null_evict is floor-only
                        "%.4f\t%.4f\t%.4f\t%.4f\n",
                        rep, i, mb, pt_log.victim_smid, smids_file.c_str(),
                        pt_log.stressor_rounds_total, rb_p.lo, rb_p.med, rb_p.hi, n_distinct_p,
                        pt_log.stressor_ts_min, pt_log.stressor_ts_max,
                        pt_log.victim_gt_first, pt_log.victim_gt_last,
                        dt_p.start_offset_ns, dt_p.overlap_frac,
                        (void*)warm_rig.victim.d, (void*)pt_log.stressor_base_ptr,
                        thr_raw, sweep_hz, pt_wall_s,
                        cpu_p, cpu_node_p, stop_node_p,
                        q4_p[0], q4_p[1], q4_p[2], q4_p[3]);
                    write_variant_sidefiles(pt_log, rep, i, mb);   // r7: no-op without B3/B5
                }

                // Bracket: hi = first point with rate >= 0.10; lo = last point below 0.10 before hi.
                // Points after hi are still measured and logged, but do not move the bracket.
                // NOT ep.p50_cyc < p50_threshold: see block comment above.
                // rev17w: the bracket is only meaningful on rep 0 (later reps would overwrite
                // lo_mb/hi_mb with their own, possibly different, bracket) -- gated so repeats
                // past the first do not corrupt the bisection that follows this whole block.
                if (rep == 0 && hi_mb < 0) {
                    if (ep.eviction_rate >= 0.10) hi_mb = mb;
                    else                          lo_mb = mb;
                }
            }

            // rev17w round 6, STEP 3: W50 three ways, from the SAME 13 coarse points already
            // measured above (no new GPU work) -- whole-window (every hop), Q1 only (transient,
            // hops [0,25%)), Q3-Q4 pooled (plateau, hops [50%,100%)). Each point's own
            // clock-normalised thr_raw is reused per window (the threshold doesn't change with
            // the window; only which hops are counted does).
            {
                std::vector<double> rate_whole, rate_q1, rate_plateau;
                for (size_t k = 0; k < coarse_raw_v.size(); ++k) {
                    rate_whole.push_back(window_evict_frac(coarse_raw_v[k], 0.0, 1.0, coarse_thr_v[k]));
                    rate_q1.push_back(window_evict_frac(coarse_raw_v[k], 0.0, 0.25, coarse_thr_v[k]));
                    rate_plateau.push_back(window_evict_frac(coarse_raw_v[k], 0.5, 1.0, coarse_thr_v[k]));
                }
                double w_whole = interp_w50(coarse_mb_v, rate_whole);
                double w_q1 = interp_w50(coarse_mb_v, rate_q1);
                double w_plateau = interp_w50(coarse_mb_v, rate_plateau);
                auto report_w = [&](const char* name, double w, const char* window_desc) {
                    if (std::isnan(w))
                        printf("[W50-3way] %-10s window=%-32s  W50 = no crossing in swept range\n", name, window_desc);
                    else
                        printf("[W50-3way] %-10s window=%-32s  W50 = %.2f MB\n", name, window_desc, w);
                    cal_f64(fmt("w50_3way_%s_r%d", name, rep).c_str(), std::isnan(w) ? -1.0 : w);
                };
                report_w("whole", w_whole, "all hops [0,100%) of each point");
                report_w("q1", w_q1, "transient, hops [0,25%) of each point");
                report_w("plateau", w_plateau, "steady state, hops [50,100%) of each point");
            }
            if (g_evict_csv) { fclose(g_evict_csv); g_evict_csv = nullptr; }
            if (g_points_tsv) fflush(g_points_tsv);
        }

        // rev17w: --w50-only stops right here, after the coarse sweep (and all its repeats) and
        // its CSV(s) are closed -- before the bisection and everything downstream (pressure
        // sweep, S11.5, S12, model, final report, Elvinger, s12_extended), per the task spec.
        if (g_w50_only) {
            if (g_points_tsv) { fclose(g_points_tsv); g_points_tsv = nullptr; }
            r7_close();   // r7: no-op unless an r7 side file / B5 state exists
            free_rig(warm_rig);
            free_green();
            free_flush_buf();
            // cal_write(false), not cal_close(): final_report() (not reached in this mode) is
            // what writes "complete": true, and this run is deliberately incomplete by request.
            cal_write(false);
            printf("[w50-only] stopping after the S11.4b coarse sweep, as requested.\n");
            exit(0);
        }

        // FIX (round 5, E2): the null-control recording/verdict now happens per repeat, inside
        // the loop above, right where null_evict is computed and in scope. See that block for
        // the key-naming rule (unsuffixed key = rep 0 only; every repeat also gets its own
        // "null_eviction_rate_floor_r<k>" key).

        if (lo_mb < 0 || hi_mb < 0) {
            push_verdict("S11.4b", "W_interference binary search", WARN,
                fmt("coarse sweep did not bracket threshold using eviction_rate >= 0.10 — "
                    "check stressor WS > 0.50xL2 = %.1f MB produces eviction_rate > 0.10",
                    g_topo.l2_bytes * 0.5 / 1048576.0));
        } else {
            printf("  bracket: lo=%.1f MB (clean)  hi=%.1f MB (evicted)\n", lo_mb, hi_mb);

            // 5 INDEPENDENT BINARY SEARCHES
            std::vector<double> w_trials;
            w_trials.reserve(5);

            for (int trial = 0; trial < 5; ++trial) {
                double bs_lo = lo_mb, bs_hi = hi_mb;
                double w_this_trial = hi_mb;
                double w_evict_rate_at_cliff = 1.0;

                for (int step = 0; step < 6; ++step) {
                    double mid_mb = (bs_lo + bs_hi) / 2.0;
                    size_t mid_elems = (size_t)(mid_mb * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
                    EvictPoint ep = measure_eviction_rate(
                        warm_rig, mid_elems, n_hops, l2_lat, hbm_lat);

                    printf("  trial %d step %d: %.2f MB  p50=%.0f  "
                           "evict_rate=%.4f  [lo=%.2f hi=%.2f]\n",
                           trial, step, mid_mb, ep.p50_cyc,
                           ep.eviction_rate, bs_lo, bs_hi);

                    // BISECTION CRITERION: eviction_rate < 0.10 = still clean → search higher.
                    // NOT ep.p50_cyc < p50_threshold: see block comment above.
                    if (ep.eviction_rate < 0.10) {
                        bs_lo = mid_mb;
                    } else {
                        bs_hi = mid_mb;
                        w_this_trial = mid_mb;
                        w_evict_rate_at_cliff = ep.eviction_rate;
                    }
                }
                printf("  trial %d result: W = %.2f MB  evict_rate_at_cliff = %.3f\n",
                       trial, w_this_trial, w_evict_rate_at_cliff);
                w_trials.push_back(w_this_trial);
            }

            double w_low  = *std::min_element(w_trials.begin(), w_trials.end());
            double w_high = *std::max_element(w_trials.begin(), w_trials.end());
            double w_range = w_high - w_low;

            // Diagnostic gate, NOT an abort: a wide range is a finding the paper must report.
            // DECISION: gate = 3/8 of the coarse bracket width, not a fixed 3.0 MB.  Hamilton flag:
            // the Rev12 bracket is 0.25x→0.50x L2 = 13.1→26.2 MB (width ~13.1 MB, gate ~4.9 MB);
            // the old 3.0 value was not set against an ~8 MB bracket.  The 3/8 factor is a choice,
            // not derived from instrument precision: 6 bisection steps give bracket/64 resolution,
            // but the range measures spread across trials, not resolution.  Diagnostic only.
            const double gate_threshold = (hi_mb - lo_mb) * 0.375;
            cal_f64("s11_4b_range_gate_mb", gate_threshold);
            if (w_range > gate_threshold) {
                push_verdict("S11.4b.gate", "W_interference range gate", WARN,
                    fmt("range=%.2f MB > gate %.2f MB (bracket %.1f-%.1f MB) — non-monotone signal "
                        "suspected near cliff. Diagnose before proceeding to "
                        "geometric validation. Possible causes: PLRU instability "
                        "at this victim size, thermal throttle, GPU clock scaling. "
                        "Check: nvidia-smi -q -d CLOCK between runs.",
                        w_range, gate_threshold, lo_mb, hi_mb));
            }

            printf("\nS11.4b results:\n");
            printf("  W_interference = [%.2f, %.2f] MB stressor  range = %.2f MB\n",
                   w_low, w_high, w_range);
            printf("  combined [victim + W]: [%.2f, %.2f] MB\n",
                   victim_mb + w_low, victim_mb + w_high);
            printf("  (range = PLRU set-conflict uncertainty band across 5 independent runs)\n");

            cal_f64("w_interference_low_mb",           w_low);
            cal_f64("w_interference_high_mb",          w_high);
            cal_f64("w_interference_range_mb",         w_range);
            cal_f64("w_interference_combined_low_mb",  victim_mb + w_low);
            cal_f64("w_interference_combined_high_mb", victim_mb + w_high);

            push_verdict("S11.4b", "W_interference binary search", PASS,
                fmt("[W_low=%.2f, W_high=%.2f] MB stressor  range=%.2f MB  "
                    "(PLRU uncertainty band, 5 independent trials)",
                    w_low, w_high, w_range));
        }
    }

    if (g_pressure_sweep) pressure_sweep();

    // ---------------- disjoint-SM arm (S11.5) ----------------
    // Victim and stressor run on two green-context partitions with disjoint SMs, but share
    // L2 and the crossbar.  Comparing against S11.2 (same SMs for both kernels) separates
    // SM-scheduling interference (S11.2 minus S11.5) from memory-system interference (S11.5).
    // Green contexts do NOT partition L2, so the residual delta here is L2/crossbar.
    if (g_green_ok) {
        OverlapGate dj_gate{};
        Stat disj = run_warm_conc(warm_rig, warm_rig.stressor, true, &dj_gate, 0, 1.0f,
                                  g_green.sa, g_green.sb);
        double dj_delta = disj.p50 - warm_solo.p50;
        double dj_rel   = (warm_solo.p50 > 0) ? dj_delta / warm_solo.p50 : 0;
        printf("S11.5 disjoint-SM coex p50 = %.0f cyc  delta = %.0f cyc (%.1f%%)\n",
               disj.p50, dj_delta, dj_rel * 100);
        push_verdict("S11.5", "Disjoint-SM interference", (dj_delta > 50) ? PASS : WARN,
            fmt("disjoint delta=%.0f cyc (%.1f%%)", dj_delta, dj_rel * 100));
        cal_f64("s11_5_disjoint_delta_cyc", dj_delta);
    } else {
        push_verdict("S11.5", "Disjoint-SM interference", SKIP, "green contexts unavailable");
    }

    // ---------------- persistence arms (S12) ----------------
    // S12 tests mechanism, not phenomenon. warm_delta is already proven above.
    // S12 answers: is the mechanism L2 eviction (pinning helps) or HBM bandwidth
    // saturation (pinning irrelevant)?
    // Stressor is sized to the victim (13 MB), so it can fit inside the persisting budget.
    // The 2x-L2 stressor used above would overwhelm any budget, so it is not reused here.
    // Persistence window is applied before the warm preload (inside run_warm_conc).
    // The budget is read from the device at topology time (g_topo.persistingL2MaxBytes).
    ChaseArr s12_stress = chase_fill(g_topo.victim_elems);
    const size_t victim_bytes = warm_rig.victim.n * sizeof(uint32_t);
    OverlapGate unp_gate{}, pin_gate{}, half_gate{};
    Stat unpinned_coex    = run_warm_conc(warm_rig, s12_stress, true, &unp_gate,  0, 1.0f);
    Stat pinned_coex      = run_warm_conc(warm_rig, s12_stress, true, &pin_gate,
                                          g_topo.persistingL2MaxBytes, 1.0f);
    Stat half_pinned_coex = run_warm_conc(warm_rig, s12_stress, true, &half_gate,
                                          g_topo.persistingL2MaxBytes, 0.5f);
    cudaFree(s12_stress.d);

    printf("S12 unpinned_coex p50      = %.0f cyc  (no window)\n", unpinned_coex.p50);
    printf("S12 pinned_coex p50        = %.0f cyc  (budget %zu B, hitRatio 1.0, victim %zu B)\n",
           pinned_coex.p50, g_topo.persistingL2MaxBytes, victim_bytes);
    printf("S12 half_pinned_coex p50   = %.0f cyc  (budget %zu B, hitRatio 0.5)\n",
           half_pinned_coex.p50, g_topo.persistingL2MaxBytes);
    cal_f64("s12_unpinned_p50_cyc",     unpinned_coex.p50);
    cal_f64("s12_pinned_p50_cyc",       pinned_coex.p50);
    cal_f64("s12_half_pinned_p50_cyc",  half_pinned_coex.p50);

    // PASS: pinned recovers more than half of the unpinned delta, i.e.
    //       pinned < solo + 0.5 * (unpinned - solo).  Eviction is the mechanism.
    // WARN: pinned improves on unpinned but by less than half.
    // FAIL: pinned no better than unpinned.  Bandwidth saturation or window ineffective.
    double mid = warm_solo.p50 + 0.5 * (unpinned_coex.p50 - warm_solo.p50);
    Verdict pv;
    const char* pwhy;
    if (pinned_coex.p50 < mid)                        { pv = PASS; pwhy = "pinning recovers >50% of delta"; }
    else if (pinned_coex.p50 < unpinned_coex.p50 * 0.95) { pv = WARN; pwhy = "partial recovery"; }
    else                                              { pv = FAIL; pwhy = "no effect vs unpinned"; }
    push_verdict("S12", "persisting-L2 mechanism", pv,
        fmt("pinned %.0f / half %.0f / unpinned %.0f / solo %.0f cyc: %s",
            pinned_coex.p50, half_pinned_coex.p50, unpinned_coex.p50, warm_solo.p50, pwhy));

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
    printf("\n╔══ FINAL VERDICT TABLE ══ Rev17 ══ %s ══╗\n", g_topo.name);
    printf("  %-10s  %-4s  %s\n", "ID", "STAT", "detail");
    printf("  %-10s  %-4s  %s\n", "──────────", "────", "──────");
    int fails = 0, warns = 0;
    for (auto& v : g_verdicts) {
        printf("  %-10s  [%-4s]  %s%s%s\n",
               v.id, verdict_str[v.v], v.label,
               v.detail.empty() ? "" : "  →  ", v.detail.empty() ? "" : v.detail.c_str());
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

// ═════════════════════════════════════════════════════════════════════════════
// §13  rev12 additions.  Appended; no existing section, verdict ID, or struct is modified.
// ═════════════════════════════════════════════════════════════════════════════

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ── A. Elvinger copy_kernel stressor ─────────────────────────────────────────
// Source: eth-easl/gpu-util-interference, gpu_util_bench_lib/kernels.cu, copy_kernel.
// Unchanged: outer num_itr loop, inner grid-stride loop, out[i] = in[i].
// ONE ADDITION: a stop_flag check at the top of the outer loop.  Elvinger's kernel has no stop
// flag, so the harness has no way to end it early.  The check does not change which elements
// are copied or how many times.
// k_elvinger_copy_vec is NOT in Elvinger's source.  It is this harness's float4 variant.
static const long long ELV_NUM_ITR = 1000000LL;

__global__ void k_elvinger_copy(float* in, float* out, long long num_floats, long long num_itr,
                                volatile uint32_t* stop_flag) {
    size_t start = threadIdx.x + blockDim.x * blockIdx.x;
    size_t step  = (size_t)gridDim.x * blockDim.x;
    for (long long j = 0; j < num_itr; j++) {
        if (*stop_flag) break;
        for (size_t i = start; i < (size_t)num_floats; i += step)
            out[i] = in[i];
    }
}

// Harness-only vectorized variant (not from Elvinger's source).  Same structure, float4 elements.
__global__ void k_elvinger_copy_vec(float4* in, float4* out, long long num_float4s, long long num_itr,
                                    volatile uint32_t* stop_flag) {
    size_t start = threadIdx.x + blockDim.x * blockIdx.x;
    size_t step  = (size_t)gridDim.x * blockDim.x;
    for (long long j = 0; j < num_itr; j++) {
        if (*stop_flag) break;
        for (size_t i = start; i < (size_t)num_float4s; i += step)
            out[i] = in[i];
    }
}

struct ElvingerStressor {
    float* d_in;
    float* d_out;
    size_t num_floats;
    int    blocks;
    int    threads;
};

static ElvingerStressor make_elvinger_stressor(size_t bytes, int blocks, int threads) {
    ElvingerStressor s{};
    s.num_floats = bytes / sizeof(float);
    s.blocks     = blocks;
    s.threads    = threads;
    CK(cudaMalloc(&s.d_in,  bytes));
    CK(cudaMalloc(&s.d_out, bytes));
    CK(cudaMemset(s.d_in,  1, bytes));
    CK(cudaMemset(s.d_out, 0, bytes));
    return s;
}

static void free_elvinger_stressor(ElvingerStressor& s) {
    cudaFree(s.d_in);
    cudaFree(s.d_out);
    s = ElvingerStressor{};
}

// Mapped host stop flag for the copy stressor.  Allocated once, on first use.
static volatile uint32_t* h_stop_e = nullptr;
static uint32_t*          d_stop_e = nullptr;
static void init_copy_stop() {
    if (h_stop_e) return;
    CK(cudaHostAlloc((void**)&h_stop_e, sizeof(uint32_t), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_stop_e, (void*)h_stop_e, 0));
    *h_stop_e = 0u;
}

// ── B. Fused warm + time kernel ──────────────────────────────────────────────
// One thread does both phases, so the warp never idles between them and there is no
// kernel boundary or host sync.  The warm is serialized through one thread (acc ^= v waits on
// each load), so a warm of the victim takes on the order of 100 ms.  That is slow but expected.
// One launch shape for every caller.  Phase 1 warms across all FUSED_THREADS threads; the
// barrier separates it from the single-thread chase in Phase 2.
static const int FUSED_THREADS = 256;

// Launch as <<<1, FUSED_THREADS>>>.
__global__ void k_fused_warm_chase(const uint32_t* __restrict__ arr, size_t n, uint32_t rounds,
                                   uint64_t* __restrict__ lat_out, uint32_t* __restrict__ sink,
                                   volatile uint32_t* go_flag) {
    // Gate: all threads wait
    while (atomicAdd((uint32_t*)go_flag, 0u) == 0u) {}

    // Phase 1 — WARM: parallel across all threads in the block, one ld.ca per 32B sector.
    // Matches k_warm's access pattern: arr[s * 8] for sector s.
    const size_t n_sec = n / 8;
    uint32_t acc = 0;
    for (size_t s = (size_t)threadIdx.x; s < n_sec; s += blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(arr + s * 8) : "memory");
        acc ^= v;
    }
    // Barrier: no thread enters Phase 2 until all warm loads are issued by all threads.
    __syncthreads();
    if (acc == 0xDEADBEEFu) stcs(sink, acc);  // DCE prevention

    // Phase 2 — TIME: single thread only. No boundary, no sync, no host round-trip.
    if (threadIdx.x != 0) return;
    uint32_t idx = 0;
    for (uint32_t r = 0; r < rounds; ++r) {
        uint64_t t0 = clk_dep(idx);
        idx = hop8(arr, (uint32_t)(idx % n));
        uint64_t t1 = clk_dep(idx);
        lat_out[r] = (t1 - t0) / 8u;
    }
    stcs(sink, idx);
}

// Solo fused warm + time on the default stream (or stream s).  Gate is h_go, which the
// caller leaves at 1.  Verdict S_FUSED.1 uses the S11.3 threshold (p50 <= 400 cyc).
static Stat run_fused_warm(Rig& rig, bool& ok, bool emit_verdict = true, cudaStream_t s = nullptr) {
    *h_go = 1u;
    uint32_t* d_sink;
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    k_fused_warm_chase<<<1, FUSED_THREADS, 0, s>>>(rig.victim.d, rig.victim.n, (uint32_t)rig.n_rounds,
                                        rig.d_lat, d_sink, d_go);
    CK(cudaStreamSynchronize(s));
    std::vector<uint64_t> h_lat(rig.n_rounds);
    CK(cudaMemcpy(h_lat.data(), rig.d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaFree(d_sink);

    std::vector<double> lats;
    lats.reserve(h_lat.size());
    for (uint64_t v : h_lat) lats.push_back((double)v);
    Stat st = Stat::compute(lats);

    ok = st.p50 <= 400.0;
    if (emit_verdict) {
        if (ok)
            push_verdict("S_FUSED.1", "Fused warm L2 residency", PASS,
                fmt("fused warm p50 = %.0f cyc (<= 400)", st.p50));
        else
            push_verdict("S_FUSED.1", "Fused warm L2 residency", FAIL,
                fmt("fused warm p50 = %.0f cyc (> 400)", st.p50));
    }
    return st;
}

// ── Generic victim-vs-copy runner ────────────────────────────────────────────
// Mirrors run_warm_conc (which is not modified).  Adds: a copy stressor (Elvinger), a fused or
// split warm+chase victim, and an optional stream for each side.
// fused=true : k_fused_warm_chase on sv.
// fused=false: k_warm then k_victim, both on sv (split version).
static Stat run_victim_vs_copy(Rig& rig, const ElvingerStressor* st, bool vec, bool fused,
                               size_t persist_bytes, float hit_ratio,
                               cudaStream_t sv, cudaStream_t ss) {
    *h_go     = 0u;
    *h_stop_e = 0u;

    cudaStreamAttrValue attr{};
    if (persist_bytes > 0) {
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes));
        attr.accessPolicyWindow.base_ptr  = rig.victim.d;
        attr.accessPolicyWindow.num_bytes = rig.victim.n * sizeof(uint32_t);
        attr.accessPolicyWindow.hitRatio  = hit_ratio;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        CK(cudaStreamSetAttribute(sv, cudaStreamAttributeAccessPolicyWindow, &attr));
    }

    if (st) {
        if (vec)
            k_elvinger_copy_vec<<<st->blocks, st->threads, 0, ss>>>(
                (float4*)st->d_in, (float4*)st->d_out, (long long)(st->num_floats / 4),
                ELV_NUM_ITR, d_stop_e);
        else
            k_elvinger_copy<<<st->blocks, st->threads, 0, ss>>>(
                st->d_in, st->d_out, (long long)st->num_floats, ELV_NUM_ITR, d_stop_e);
    }

    static uint32_t* d_wsink = nullptr;
    if (!d_wsink) CK(cudaMalloc(&d_wsink, sizeof(uint32_t)));
    if (fused) {
        k_fused_warm_chase<<<1, FUSED_THREADS, 0, sv>>>(rig.victim.d, rig.victim.n, (uint32_t)rig.n_rounds,
                                             rig.d_lat, d_wsink, d_go);
    } else {
        int wt = 256;
        int wb = std::min((int)((rig.victim.n / 8 + wt - 1) / wt), g_topo.sm_count * 4);
        k_warm<<<wb, wt, 0, sv>>>(rig.victim.d, rig.victim.n, d_wsink);
        k_victim<<<1, 32, 0, sv>>>(rig.victim.d, (uint32_t)rig.victim.n, (uint32_t)rig.n_rounds,
                                   rig.d_lat, rig.d_gt, rig.d_sink, d_go);
    }

    __atomic_store_n(h_go, 1u, __ATOMIC_SEQ_CST);
    CK(cudaStreamSynchronize(sv));
    *h_stop_e = 1u;
    std::atomic_thread_fence(std::memory_order_release);
    if (st) CK(cudaStreamSynchronize(ss));

    if (persist_bytes > 0) {
        attr.accessPolicyWindow.num_bytes = 0;
        CK(cudaStreamSetAttribute(sv, cudaStreamAttributeAccessPolicyWindow, &attr));
        CK(cudaCtxResetPersistingL2Cache());
        CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }

    std::vector<uint64_t> h_lat(rig.n_rounds);
    CK(cudaMemcpy(h_lat.data(), rig.d_lat, rig.n_rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    std::vector<double> lats;
    lats.reserve(h_lat.size());
    for (uint64_t v : h_lat) lats.push_back((double)v);
    return Stat::compute(lats);
}

// 1-D k-means, k=2.  Copied from partition_probe's logic; partition_probe is not modified.
static void kmeans2(const std::vector<double>& v, double& c0, double& c1, size_t& n0, size_t& n1) {
    c0 = *std::min_element(v.begin(), v.end());
    c1 = *std::max_element(v.begin(), v.end());
    n0 = n1 = 0;
    for (int iter = 0; iter < 50; ++iter) {
        double s0 = 0, s1 = 0;
        n0 = n1 = 0;
        for (double x : v) {
            if (std::fabs(x - c0) <= std::fabs(x - c1)) { s0 += x; ++n0; }
            else                                        { s1 += x; ++n1; }
        }
        if (n0 == 0 || n1 == 0) break;
        double nc0 = s0 / n0, nc1 = s1 / n1;
        bool same = std::fabs(nc0 - c0) < 1e-6 && std::fabs(nc1 - c1) < 1e-6;
        c0 = nc0; c1 = nc1;
        if (same) break;
    }
    if (c0 > c1) { std::swap(c0, c1); std::swap(n0, n1); }
}

// Bandwidth sample in GB/s.  Same kernel and timing as bandwidth(); returns the value.
static double bw_sample_gbps() {
    size_t n = g_topo.bw_elems;
    uint32_t* d_arr;
    CK(cudaMalloc(&d_arr, n * sizeof(uint32_t)));
    CK(cudaMemset(d_arr, 0, n * sizeof(uint32_t)));
    uint64_t* d_bytes; uint32_t* d_sink;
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
    cudaFree(d_arr); cudaFree(d_bytes); cudaFree(d_sink);
    double s = std::chrono::duration<double>(t1 - t0).count();
    return h_bytes / (s * 1e9);
}

// ── C. Elvinger Figure 3 replication (cycle-level) ───────────────────────────
// Victim: fused and split warm+chase on g_green.sa.  Stressor: k_elvinger_copy on g_green.sb.
// NOTE: the green split from S9.1 gives two partitions of 64 SMs each (132/2 rounded down to a
// multiple of 8), so the stressor partition has 64 SMs, not the 68 in the spec.
static void elvinger_figure3_replication() {
    printf("\n=== C. ELVINGER FIG 3 (cycle-level) ===\n");
    if (!g_green_ok) {
        push_verdict("S_ELV.1", "Elvinger Fig3 replication", SKIP, "green contexts unavailable");
        return;
    }
    init_copy_stop();
    CK(cudaFuncSetCacheConfig(k_elvinger_copy, cudaFuncCachePreferShared));

    Rig rig = make_rig();
    cudaStream_t sv = g_green.sa, ss = g_green.sb;
    const int stress_blocks  = 2 * g_green.sm_count;
    const int stress_threads = 256;

    // Baseline: 10 solo runs per mode, median.
    std::vector<double> bf, bs;
    for (int i = 0; i < 10; ++i) {
        bf.push_back(run_victim_vs_copy(rig, nullptr, false, true,  0, 1.0f, sv, ss).p50);
        bs.push_back(run_victim_vs_copy(rig, nullptr, false, false, 0, 1.0f, sv, ss).p50);
    }
    double base_f = median_of(bf), base_s = median_of(bs);
    printf("baseline (10 solo runs): fused=%.0f cyc  split=%.0f cyc\n", base_f, base_s);

    static const double fracs[] = { 0.05, 0.10, 0.16, 0.25, 0.32, 0.50, 0.75, 1.00 };
    printf("  stressor_MB  stressor_frac  warm_solo_fused  warm_solo_split  delta_fused_cyc  "
           "delta_split_cyc  slowdown_ratio_fused  slowdown_ratio_split\n");
    for (double frac : fracs) {
        size_t bytes = (size_t)((double)g_topo.l2_bytes * frac) & ~(size_t)15;
        ElvingerStressor st = make_elvinger_stressor(bytes, stress_blocks, stress_threads);

        l2_flush();
        Stat cf = run_victim_vs_copy(rig, &st, false, true,  0, 1.0f, sv, ss);
        l2_flush();
        Stat cs = run_victim_vs_copy(rig, &st, false, false, 0, 1.0f, sv, ss);
        free_elvinger_stressor(st);

        double ratio_f = cf.p50 / base_f;
        double ratio_s = cs.p50 / base_s;
        printf("  %11.1f  %13.2f  %15.0f  %15.0f  %15.0f  %15.0f  %20.2f  %20.2f\n",
               bytes / 1048576.0, frac, cf.p50, cs.p50, cf.p50 - base_f, cs.p50 - base_s,
               ratio_f, ratio_s);

        // Verdicts use the predictions written in the spec (not values read from the paper's
        // figure, which were not in the fetched source).  Bands are generous at this stage.
        if (frac <= 0.165) {
            bool ok = ratio_f >= 0.77 && ratio_f <= 1.30;
            push_verdict("S_ELV.1", "Elvinger Fig3 (<=0.16xL2 no slowdown)", ok ? PASS : WARN,
                fmt("%.2fxL2 (%.1f MB): fused ratio %.2f, expected ~1.0", frac, bytes / 1048576.0, ratio_f));
        } else if (frac > 0.31 && frac < 0.33) {
            bool ok = ratio_f >= 1.30;
            push_verdict("S_ELV.1", "Elvinger Fig3 (0.32xL2 rising)", ok ? PASS : WARN,
                fmt("%.2fxL2 (%.1f MB): fused ratio %.2f, expected to rise toward ~2", frac, bytes / 1048576.0, ratio_f));
        } else if (frac >= 0.749) {
            bool ok = ratio_f >= 1.10 && ratio_f <= 1.30;
            push_verdict("S_ELV.1", "Elvinger Fig3 (plateau)", ok ? PASS : WARN,
                fmt("%.2fxL2 (%.1f MB): fused ratio %.2f, expected 1.1-1.3", frac, bytes / 1048576.0, ratio_f));
        } else {
            push_verdict("S_ELV.1", "Elvinger Fig3 (no spec prediction)", WARN,
                fmt("%.2fxL2 (%.1f MB): fused ratio %.2f — spec gives no prediction at this size",
                    frac, bytes / 1048576.0, ratio_f));
        }
    }
    free_rig(rig);
}

// ── D. Mechanism attribution with null arm (S12 extension) ───────────────────
// Same ordering rule as S12: the persist window is set before the warm (inside
// run_victim_vs_copy).  Gated on g_green_ok because the arms run on g_green.sa / sb.
static void s12_extended_mechanism() {
    printf("\n=== D. S12_EXT mechanism attribution ===\n");
    if (!g_green_ok) {
        push_verdict("S12_EXT", "Mechanism attribution (copy stressor)", SKIP, "green contexts unavailable");
        return;
    }
    init_copy_stop();

    Rig rig = make_rig();
    cudaStream_t sv = g_green.sa, ss = g_green.sb;
    const size_t victim_bytes = rig.victim.n * sizeof(uint32_t);
    const size_t null_bytes   = (size_t)((double)g_topo.l2_bytes * 0.02) & ~(size_t)15;
    const size_t strong_bytes = (size_t)(2.0 * g_topo.l2_bytes) & ~(size_t)15;
    const int    blocks  = 2 * g_green.sm_count;
    const int    threads = 256;
    const size_t budget  = g_topo.persistingL2MaxBytes;

    ElvingerStressor s_victim = make_elvinger_stressor(victim_bytes, blocks, threads);
    ElvingerStressor s_null   = make_elvinger_stressor(null_bytes,   blocks, threads);
    ElvingerStressor s_strong = make_elvinger_stressor(strong_bytes, blocks, threads);

    struct Arm { const char* name; const ElvingerStressor* st; bool vec; size_t persist; float hit; };
    Arm arms[] = {
        { "A baseline (no stressor)",       nullptr,   false, 0,      1.0f },
        { "B copy_unpinned",                &s_victim, false, 0,      1.0f },
        { "C copy_pinned",                  &s_victim, false, budget, 1.0f },
        { "D copy_half_pinned",             &s_victim, false, budget, 0.5f },
        { "E null_arm (0.02xL2, pinned)",   &s_null,   false, budget, 1.0f },
        { "F strong_unpinned (2xL2 vec)",   &s_strong, true,  0,      1.0f },
        { "G strong_pinned (2xL2 vec)",     &s_strong, true,  budget, 1.0f },
    };
    const int n_arms = 7;
    double p50[7];

    // Reset rig to known L2-resident state before arm A.
    // Without this, arm A reflects rig state after S11/S12 operations
    // (partially evicted victim, budget reset to 0), not a clean baseline.
    {
        l2_flush();
        static uint32_t* d_pre_sink = nullptr;
        if (!d_pre_sink) CK(cudaMalloc(&d_pre_sink, sizeof(uint32_t)));
        int wt = 256;
        int wb = std::min((int)((rig.victim.n / 8 + wt - 1) / wt),
                          g_topo.sm_count * 4);
        k_warm<<<wb, wt, 0, sv>>>(rig.victim.d, rig.victim.n, d_pre_sink);
        CK(cudaStreamSynchronize(sv));
    }

    printf("  arm                            stressor_MB  persist  p50_cyc  delta_cyc  delta_pct\n");
    for (int i = 0; i < n_arms; ++i) {
        Stat s = run_victim_vs_copy(rig, arms[i].st, arms[i].vec, false, arms[i].persist, arms[i].hit, sv, ss);
        p50[i] = s.p50;
        double mb = arms[i].st ? (arms[i].st == &s_victim ? victim_bytes :
                                  arms[i].st == &s_null   ? null_bytes   : strong_bytes) / 1048576.0 : 0.0;
        printf("  %-30s %11.1f  %7s  %7.0f  %9.0f  %8.1f%%\n",
               arms[i].name, mb, arms[i].persist > 0 ? "yes" : "no",
               s.p50, s.p50 - p50[0], 100.0 * (s.p50 - p50[0]) / p50[0]);
    }

    free_elvinger_stressor(s_victim);
    free_elvinger_stressor(s_null);
    free_elvinger_stressor(s_strong);
    free_rig(rig);

    push_verdict("S12_EXT.baseline", "Section D baseline state",
        (p50[0] <= 400.0) ? PASS : WARN,
        fmt("arm A = %.0f cyc (expected ~327; >400 means rig contaminated)",
            p50[0]));

    // Confound check: if the null arm (tiny stressor, pinned) is >50 cyc faster than baseline,
    // the persist budget itself is changing the victim, so the pinned arms are suspect.
    bool confound = (p50[4] < p50[0] - 50.0);
    if (confound)
        push_verdict("S12_EXT.confound", "Budget confound (null arm)", WARN,
            fmt("CONFOUND_DETECTED: null arm %.0f vs baseline %.0f cyc (-%.0f)",
                p50[4], p50[0], p50[0] - p50[4]));
    else
        push_verdict("S12_EXT.confound", "Budget confound (null arm)", PASS,
            fmt("null arm %.0f vs baseline %.0f cyc", p50[4], p50[0]));

    // Recovery on the victim-sized copy stressor (arms B, C, D).
    double gap = p50[1] - p50[0];
    double recov_c = (gap > 0) ? (p50[1] - p50[2]) / gap : 0.0;
    Verdict v;
    const char* why;
    if (gap <= 0)                              { v = WARN; why = "no unpinned delta to recover"; }
    else if (p50[2] < p50[0] + 0.5 * gap)      { v = PASS; why = "pinning recovers >50%: eviction mechanism"; }
    else if (recov_c >= 0.25)                  { v = WARN; why = "partial recovery (25-50%)"; }
    else                                       { v = FAIL; why = "no recovery: bandwidth saturation or budget confound"; }
    push_verdict("S12_EXT", "Mechanism attribution (copy stressor)", v,
        fmt("recovery %.0f%% of unpinned delta (C vs B); %s%s",
            100.0 * recov_c, why, confound ? " [CONFOUND_DETECTED]" : ""));
}

// Ambient medians, exported for the latency fallback in main().  Set by ambient_interference_measurement().
static double g_amb_l2 = 0.0, g_amb_hbm = 0.0, g_amb_frac = 0.0;

// ── E. Ambient load measurement ──────────────────────────────────────────────
// 200 solo fused trials in 10 windows of 20.  Per window: one bandwidth sample (k_bw) and one
// clock probe.  DEVIATION from spec: the GHz probe runs once per window (10 samples), not once
// per trial, because a per-trial clock probe would add its own load to the measurement.
static void ambient_interference_measurement() {
    printf("\n=== E. AMBIENT LOAD (200 trials) ===\n");
    Rig rig = make_rig();

    const int windows = 10, per_window = 20;
    std::vector<double> trial_p50;
    std::vector<double> bw_samples, window_mean, ghz_samples;
    trial_p50.reserve(windows * per_window);

    uint64_t* d_clk; CK(cudaMalloc(&d_clk, 2 * sizeof(uint64_t)));
    for (int w = 0; w < windows; ++w) {
        bw_samples.push_back(bw_sample_gbps());

        auto wall0 = std::chrono::high_resolution_clock::now();
        k_clock_probe<<<1, 32>>>(d_clk, 1u << 22);
        CK(cudaDeviceSynchronize());
        auto wall1 = std::chrono::high_resolution_clock::now();
        uint64_t hc[2];
        CK(cudaMemcpy(hc, d_clk, sizeof(hc), cudaMemcpyDeviceToHost));
        ghz_samples.push_back(hc[0] / (std::chrono::duration<double>(wall1 - wall0).count() * 1e9));

        double sum = 0;
        for (int t = 0; t < per_window; ++t) {
            bool ok = false;
            double p = run_fused_warm(rig, ok, false).p50;
            trial_p50.push_back(p);
            sum += p;
        }
        window_mean.push_back(sum / per_window);
    }
    cudaFree(d_clk);
    free_rig(rig);

    // Classify trials: 1-D k-means k=2 on the 200 p50 values.  The lower cluster is L2.
    double c0, c1; size_t n0, n1;
    kmeans2(trial_p50, c0, c1, n0, n1);
    std::vector<double> l2v, hbmv;
    for (double p : trial_p50) (std::fabs(p - c0) <= std::fabs(p - c1) ? l2v : hbmv).push_back(p);
    double frac_l2 = (double)l2v.size() / trial_p50.size();
    double med_l2  = l2v.empty()  ? 0.0 : median_of(l2v);
    double med_hbm = hbmv.empty() ? 0.0 : median_of(hbmv);
    g_amb_l2 = med_l2;  g_amb_hbm = med_hbm;  g_amb_frac = frac_l2;

    double ghz_min = *std::min_element(ghz_samples.begin(), ghz_samples.end());
    double ghz_max = *std::max_element(ghz_samples.begin(), ghz_samples.end());
    double ghz_spread = (ghz_min > 0) ? (ghz_max - ghz_min) / ghz_min : 0.0;
    bool throttle = ghz_spread > 0.05;

    // Pearson r between bandwidth and window mean latency (10 windows).
    double mx = 0, my = 0;
    for (int i = 0; i < windows; ++i) { mx += bw_samples[i]; my += window_mean[i]; }
    mx /= windows; my /= windows;
    double cov = 0, vx = 0, vy = 0;
    for (int i = 0; i < windows; ++i) {
        cov += (bw_samples[i] - mx) * (window_mean[i] - my);
        vx  += (bw_samples[i] - mx) * (bw_samples[i] - mx);
        vy  += (window_mean[i] - my) * (window_mean[i] - my);
    }
    double pearson = (vx * vy > 0) ? cov / std::sqrt(vx * vy) : std::nan("");

    printf("ambient_l2_hit_fraction: %.1f%%  (n_l2=%zu n_hbm=%zu)\n", 100.0 * frac_l2, l2v.size(), hbmv.size());
    printf("ambient_median_l2_latency: %.0f cyc\n", med_l2);
    printf("ambient_median_hbm_latency: %.0f cyc\n", med_hbm);
    printf("ghz window spread: %.2f%%  thermal_throttle_suspected: %s\n",
           100.0 * ghz_spread, throttle ? "yes" : "no");
    printf("bw_latency_pearson_r: %.3f\n", pearson);
    printf("  window  bw_GBps  mean_p50_cyc  ghz\n");
    for (int i = 0; i < windows; ++i)
        printf("  %6d  %7.1f  %12.0f  %.3f\n", i, bw_samples[i], window_mean[i], ghz_samples[i]);

    cal_f64("ambient_l2_hit_fraction", frac_l2);
    cal_f64("ambient_median_l2_cyc",   med_l2);
    cal_f64("ambient_median_hbm_cyc",  med_hbm);
    cal_bool("ambient_thermal_throttle_suspected", throttle);
    cal_f64("ambient_bw_latency_pearson_r", pearson);
    cal_write(false);

    if (frac_l2 > 0.5)
        push_verdict("S_AMB.1", "Ambient L2 hit rate", PASS,
            fmt("%.0f%% of trials hit L2", 100.0 * frac_l2));
    else if (frac_l2 >= 0.1)
        push_verdict("S_AMB.1", "Ambient L2 hit rate", WARN,
            fmt("%.0f%% of trials hit L2", 100.0 * frac_l2));
    else
        push_verdict("S_AMB.1", "Ambient L2 hit rate", FAIL,
            fmt("%.0f%% of trials hit L2: cluster too loaded for L2 measurement", 100.0 * frac_l2));
}

// HBM-miss latency for this run: cold single-pass chase over 2xL2 (above_elems).
// NOT ladder pts.back(): the largest ladder point is 1.14xL2, where p50 stays at L2 latency.
// Here the cache is flushed and the array is NOT warmed, so the hops are first-touch misses.
// One launch only: a second rep from the same start would re-walk lines the first rep loaded.
static double measure_hbm_latency() {
    ChaseArr ca = chase_fill(g_topo.above_elems);
    l2_flush();
    const int rounds = 2048;
    uint64_t* d_lat;  uint32_t* d_sink;  uint64_t* d_round;
    CK(cudaMalloc(&d_lat,   sizeof(uint64_t)));
    CK(cudaMalloc(&d_sink,  sizeof(uint32_t)));
    CK(cudaMalloc(&d_round, rounds * sizeof(uint64_t)));
    k_chase<<<1, 32>>>(ca.d, (uint32_t)ca.n, rounds, d_lat, d_sink, d_round);
    CK(cudaDeviceSynchronize());
    std::vector<uint64_t> h_round(rounds);
    CK(cudaMemcpy(h_round.data(), d_round, rounds * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    cudaFree(d_lat); cudaFree(d_sink); cudaFree(d_round); cudaFree(ca.d);
    std::vector<double> lats(h_round.begin(), h_round.end());
    return Stat::compute(lats).p50;
}

// --cal-input <path>: read l2_lat_cyc and hbm_lat_cyc from a prior run's calibration JSON.
// Parses the exact `"key": value` form cal_f64() writes.  Returns false on any missing or
// non-positive value; the caller exits.
static bool load_cal_input(const std::string& path) {
    FILE* fp = fopen(path.c_str(), "r");
    if (!fp) { perror(path.c_str()); return false; }
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, fp)) > 0) s.append(buf, n);
    fclose(fp);
    auto grab = [&](const char* key, double& out) {
        std::string k = std::string("\"") + key + "\":";
        size_t p = s.find(k);
        return p != std::string::npos && sscanf(s.c_str() + p + k.size(), " %lf", &out) == 1;
    };
    double l2 = 0.0, hbm = 0.0;
    if (!grab("l2_lat_cyc", l2) || !grab("hbm_lat_cyc", hbm) || l2 <= 0.0 || hbm <= 0.0) {
        fprintf(stderr, "ERROR: %s lacks positive l2_lat_cyc / hbm_lat_cyc\n", path.c_str());
        return false;
    }
    g_topo.l2_lat  = l2;
    g_topo.hbm_lat = hbm;
    printf("latency reference loaded from %s: l2_lat=%.1f  hbm_lat=%.1f cyc\n", path.c_str(), l2, hbm);
    return true;
}

int main(int argc, char** argv) {
    {
        const char* gpu_env = getenv("CUDA_VISIBLE_DEVICES");
        time_t now = time(nullptr);
        char ts[32];
        strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&now));
        printf("╔══════════════════════════════════════════════════════════════════╗\n");
        printf("║  h100_verify Rev17  │  GPU %s  │  %s  ║\n", gpu_env ? gpu_env : "unset", ts);
        printf("╚══════════════════════════════════════════════════════════════════╝\n");
    }
    std::string cal_path = "calibration.json";
    std::string out_prefix;             // empty = not given
    bool do_smem    = false;
    bool node4      = false;
    bool no_ladder  = false;
    bool victim_set = false;
    std::string cal_input;              // --cal-input <path>: latency reference from a ladder run

    // --output-prefix P writes P.json, so parallel [2.1] runs don't overwrite each other's
    // calibration file.  Takes precedence over --cal regardless of argument order.
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--cal")    && i+1 < argc) cal_path = argv[++i];
        if (!strcmp(argv[i], "--output-prefix") && i+1 < argc) out_prefix = argv[++i];
        if (!strcmp(argv[i], "--victim-mb") && i+1 < argc) { g_victim_mb_override = atof(argv[++i]); victim_set = true; }
        if (!strcmp(argv[i], "--no-ladder")) no_ladder = true;
        if (!strcmp(argv[i], "--pressure-sweep")) g_pressure_sweep = true;
        if (!strcmp(argv[i], "--cal-input") && i+1 < argc) cal_input = argv[++i];
        if (!strcmp(argv[i], "--smem"))  do_smem = true;
        if (!strcmp(argv[i], "--node4")) node4   = true;
        // rev17w flags. All default to base-file behavior; see the globals' own comments.
        if (!strcmp(argv[i], "--outdir")      && i+1 < argc) { init_outdir(argv[++i]); }
        if (!strcmp(argv[i], "--w50-only"))    g_w50_only = true;
        if (!strcmp(argv[i], "--w50-log"))     g_w50_log  = true;
        if (!strcmp(argv[i], "--w50-repeat")  && i+1 < argc) g_w50_repeat_n = atoi(argv[++i]);
        if (!strcmp(argv[i], "--w50-realloc")) g_w50_realloc = true;
        if (!strcmp(argv[i], "--stop-flag-device")) g_stop_flag_device = true;
        if (!strcmp(argv[i], "--victim-hops") && i+1 < argc) g_victim_hops = atoi(argv[++i]);
        // r7 flags. All opt-in; see the r7 globals.
        if (!strcmp(argv[i], "--chain-seed") && i+1 < argc) {
            g_chain_seed = (unsigned)strtoul(argv[++i], nullptr, 10); g_chain_seed_set = true; }
        if (!strcmp(argv[i], "--stressor-seed") && i+1 < argc) {
            g_stressor_seed = (unsigned)strtoul(argv[++i], nullptr, 10); g_stressor_seed_set = true; }
        if (!strcmp(argv[i], "--dup-first-level")) g_dup_first_level = true;
        if (!strcmp(argv[i], "--dup-skip-warm"))   g_dup_skip_warm = true;
        if (!strcmp(argv[i], "--stressor-stamp-every") && i+1 < argc) {
            g_stamp_every = atoi(argv[++i]);
            if (g_stamp_every < 1) { fprintf(stderr, "--stressor-stamp-every must be >= 1\n"); return 1; } }
        if (!strcmp(argv[i], "--flag-poll-every") && i+1 < argc) {
            g_flag_poll_every = atoi(argv[++i]);
            if (g_flag_poll_every < 1) { fprintf(stderr, "--flag-poll-every must be >= 1\n"); return 1; } }
        if (!strcmp(argv[i], "--ts-atomics-off")) g_ts_atomics_off = true;
        if (!strcmp(argv[i], "--flag-offset") && i+1 < argc) g_flag_offset = atol(argv[++i]);
        if (!strcmp(argv[i], "--stressor-kind") && i+1 < argc) {
            const char* k = argv[++i];
            if      (!strcmp(k, "chase")) g_stressor_kind = SK_CHASE;
            else if (!strcmp(k, "copy"))  g_stressor_kind = SK_COPY;
            else if (!strcmp(k, "gemv"))  g_stressor_kind = SK_GEMV;
            else if (!strcmp(k, "fma"))   g_stressor_kind = SK_FMA;
            else if (!strcmp(k, "chase_real")) g_stressor_kind = SK_CHASE_REAL;   // r7.3
            else if (!strcmp(k, "none"))       g_stressor_kind = SK_NONE;         // r7.3
            else if (!strcmp(k, "gemv_bf16"))  g_stressor_kind = SK_GEMV_BF16;    // r7.3
            else if (!strcmp(k, "gemm_bf16"))  g_stressor_kind = SK_GEMM_BF16;    // r7.3
            else { fprintf(stderr, "--stressor-kind must be chase, copy, gemv, fma, chase_real, none, gemv_bf16 or gemm_bf16\n"); return 1; } }
        if (!strcmp(argv[i], "--gemm-m") && i+1 < argc) g_gemm_m = atoi(argv[++i]);   // r7.3
        if (!strcmp(argv[i], "--stressor-prelaunch") && i+1 < argc) g_stressor_prelaunch = atoi(argv[++i]);
        if (!strcmp(argv[i], "--stressor-max-launches") && i+1 < argc) g_stressor_max_launches = atoi(argv[++i]);
        // r7.2 flags
        if (!strcmp(argv[i], "--victim-pad-mb") && i+1 < argc) {
            g_victim_pad_mb = atoi(argv[++i]);
            if (g_victim_pad_mb <= 0 || g_victim_pad_mb % 2 != 0) {
                fprintf(stderr, "--victim-pad-mb must be a positive multiple of 2\n"); return 1; } }
        if (!strcmp(argv[i], "--victim-xor-kb") && i+1 < argc) {
            g_victim_xor_kb = atoi(argv[++i]);
            if (g_victim_xor_kb < 4 || (g_victim_xor_kb & (g_victim_xor_kb - 1)) != 0) {
                fprintf(stderr, "--victim-xor-kb must be a power of two >= 4\n"); return 1; } }
    }
    if (g_victim_hops < 1) {
        fprintf(stderr, "--victim-hops must be >= 1\n");
        return 1;
    }
    if (g_w50_repeat_n < 1) {
        fprintf(stderr, "--w50-repeat must be >= 1\n");
        return 1;
    }
    if (g_w50_realloc && g_w50_repeat_n <= 1) {
        fprintf(stderr, "--w50-realloc requires --w50-repeat N with N > 1 (nothing to realloc between)\n");
        return 1;
    }
    printf("[rev17w] SRC_SHA=%s  outdir=%s  w50_only=%d  w50_log=%d  w50_repeat=%d  w50_realloc=%d  stop_flag_device=%d\n",
           SRC_SHA, g_outdir.empty() ? "(cwd)" : g_outdir.c_str(),
           g_w50_only, g_w50_log, g_w50_repeat_n, g_w50_realloc, g_stop_flag_device);
    // r7: validation, then one line per active r7 option (none printed when no r7 flag is given).
    {
        const bool real = g_stressor_kind != SK_CHASE;
        const char* err = nullptr;
        if (g_dup_skip_warm && !g_dup_first_level)                 err = "--dup-skip-warm requires --dup-first-level";
        else if (g_flag_offset < 0 || g_flag_offset % 128 != 0)    err = "--flag-offset must be a non-negative multiple of 128";
        else if (g_flag_offset > 0 && !g_stop_flag_device)         err = "--flag-offset moves the DEVICE stop flag; it requires --stop-flag-device";
        else if (g_stamp_every > 0 && !g_w50_log)                  err = "--stressor-stamp-every requires --w50-log (stamps go to the run's side files)";
        else if (real && !g_w50_log)                               err = "--stressor-kind copy|gemv|fma requires --w50-log (dose needs the victim's globaltimer window)";
        else if (real && (g_stop_flag_device || r7_stressor_variant() || g_flag_offset > 0))
            err = "--stressor-kind copy|gemv|fma has no stop flag or atomics: drop --stop-flag-device and the B3/B4 flags";
        else if (g_stressor_prelaunch < 0)                         err = "--stressor-prelaunch must be >= 0";
        else if (g_stressor_max_launches < 1)                      err = "--stressor-max-launches must be >= 1";
        else if (g_victim_xor_kb > 0 && g_victim_mb_override > 0 && g_victim_xor_kb >= g_victim_mb_override * 1024.0)
            err = "--victim-xor-kb K must be smaller than the victim (--victim-mb)";
        else if (g_stressor_kind == SK_GEMM_BF16 && g_gemm_m < 1)  err = "--stressor-kind gemm_bf16 needs --gemm-m M (M >= 1)";   // r7.3
        else if (g_gemm_m != 0 && g_stressor_kind != SK_GEMM_BF16) err = "--gemm-m is only for --stressor-kind gemm_bf16";      // r7.3
#ifndef WITH_CUBLAS
        else if (g_stressor_kind == SK_GEMV)                       err = "--stressor-kind gemv needs a build with -DWITH_CUBLAS ... -lcublas";
        else if (g_stressor_kind == SK_GEMV_BF16 || g_stressor_kind == SK_GEMM_BF16)
            err = "--stressor-kind gemv_bf16|gemm_bf16 need a build with -DWITH_CUBLAS ... -lcublas";   // r7.3
#endif
        if (err) { fprintf(stderr, "ERROR: %s\n", err); return 1; }
        if (g_chain_seed_set || g_stressor_seed_set)
            printf("chain_seed: victim=%s stressor=%s\n",
                   g_chain_seed_set ? fmt("%u", g_chain_seed).c_str() : "default",
                   g_stressor_seed_set ? fmt("%u", g_stressor_seed).c_str() : "default");
        if (g_dup_first_level)
            printf("dup_first_level: on%s\n", g_dup_skip_warm ? "  (regular first level skips its warm)" : "");
        if (r7_stressor_variant() || g_flag_offset > 0)
            printf("stressor_variant: %s  stamp_every=%d  flag_poll_every=%d  ts_atomics_off=%d  flag_offset=%ld\n",
                   r7_stressor_variant() ? "k_stressor_x" : "k_stressor", g_stamp_every, g_flag_poll_every,
                   (int)g_ts_atomics_off, g_flag_offset);
        if (g_ts_atomics_off)
            printf("ts_atomics: per_thread_store\n");
        if (real)
            printf("stressor_kind_cfg: %s  prelaunch=%d  max_launches=%d  queue_depth=%d\n",
                   r7_kind_name(g_stressor_kind), g_stressor_prelaunch, g_stressor_max_launches, kStressorQueueDepth);
        if (g_victim_pad_mb > 0) printf("victim_pad_mb: %d\n", g_victim_pad_mb);   // r7.2 1A
        if (g_victim_xor_kb > 0) printf("victim_xor_kb: %d\n", g_victim_xor_kb);   // r7.2 1B
        if (g_stressor_kind == SK_GEMM_BF16) printf("gemm_bf16: M=%d N=%d K=%d\n", g_gemm_m, kQkvN, kQkvK);   // r7.3
#ifdef WITH_CUBLAS
        if (g_stressor_kind == SK_GEMV || g_stressor_kind == SK_GEMV_BF16 || g_stressor_kind == SK_GEMM_BF16) {   // r7.3
            int vmaj = -1, vmin = -1, vpat = -1;   // library version without a handle (no allocation here)
            cublasGetProperty(MAJOR_VERSION, &vmaj); cublasGetProperty(MINOR_VERSION, &vmin); cublasGetProperty(PATCH_LEVEL, &vpat);
            printf("cublas: library %d.%d.%d  math_mode=CUBLAS_DEFAULT_MATH (never changed by this harness)  workspace=%s\n",
                   vmaj, vmin, vpat, g_stressor_kind == SK_GEMV ? "cuBLAS default (gemv unchanged from r7)"
                                                                 : fmt("%zu B via cublasSetWorkspace", kCublasWsBytes).c_str());
        }
#endif
    }
    (void)node4;  // used in §2 when --node4 selects 4-byte node stride

    if (victim_set && g_victim_mb_override <= 0) {
        fprintf(stderr, "--victim-mb must be a positive number of MB\n");
        return 1;
    }
    // Ladder is the only thing --no-ladder skips.  Without a victim size there is nothing
    // to measure against, so refuse rather than fall back to an uncalibrated default.
    if (no_ladder && !victim_set) {
        fprintf(stderr, "--no-ladder requires --victim-mb (no victim size to fall back on)\n");
        return 1;
    }

    // --no-ladder without a latency reference would leave l2_lat = hbm_lat = 0 → thr = 0 → every
    // hop counts as evicted → S11.4b produces a silent garbage W_interference.  Refuse instead.
    if (no_ladder && cal_input.empty()) {
        fprintf(stderr,
            "ERROR: --no-ladder requires --cal-input <path>.\n"
            "       Pass the calibration JSON from the ladder run.\n"
            "       The JSON must contain l2_lat_cyc and hbm_lat_cyc.\n");
        exit(1);
    }
    // Loaded BEFORE cal_open: the default output is calibration.json, and cal_open truncates it.
    // With a ladder run, the ladder overwrites these values (last write wins).
    if (!cal_input.empty() && !load_cal_input(cal_input)) exit(1);

    // FIX (round 5, STEP 2d): --output-prefix is ALWAYS relative to --outdir when both are
    // given -- outpath() is the only place that prepends the outdir. Passing an already
    // outdir-qualified prefix (e.g. "$rundir/cal" when --outdir is also "$rundir/...") double-
    // prefixes into "<outdir>/<outdir>/cal.json". Callers (run_w50.sh) must pass a bare name.
    if (!out_prefix.empty()) cal_path = out_prefix + ".json";
    if (!g_outdir.empty()) cal_path = outpath(cal_path.c_str());
    cal_open(cal_path.c_str());
    cal_str("harness_rev", "17w");
    cal_str("src_sha", SRC_SHA);
    cal_write(false);

    // Must precede any context creation, so it goes before cudaSetDevice.
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    CK(cudaSetDevice(0));
    init_go_flag();

    printf("Build: %s %s  NO_GREEN=%s\n", __DATE__, __TIME__,
#ifdef NO_GREEN
           "yes"
#else
           "no"
#endif
    );

    printf("\n[§1] TOPOLOGY\n");
    topology();
    // Override must follow topology() (which sets victim_elems from L2 size) and precede every
    // consumer: DCE probe, ladder, partition probe, rho_confirm null/warm rigs.
    if (g_victim_mb_override > 0) {
        g_topo.victim_elems = (size_t)(g_victim_mb_override * (1<<20) / sizeof(uint32_t)) & ~(size_t)7;
        printf("victim_elems OVERRIDE: %.2f MB (%zu elems)\n", g_victim_mb_override, g_topo.victim_elems);
        cal_f64("victim_mb_override", g_victim_mb_override);
        cal_write(false);
    }
    // L2 partition count is 2 on sm_90.  Hardcoded here, not queried from the device.
    printf("[HW]  L2=%.1f MB (2 partitions)  HBM=%.0f GB  SMs=%d  Warp=%d\n",
           g_topo.l2_bytes / 1048576.0, g_topo.global_mem / 1073741824.0,
           g_topo.sm_count, g_topo.warp_size);
    printf("[L2]  capacity=%zu B  victim_elems=%zu (%.2f MB = 0.25xL2)  flush_elems=%zu (2.0xL2)\n",
           g_topo.l2_bytes, g_topo.victim_elems, g_topo.victim_elems * 4.0 / 1048576.0,
           g_topo.flush_elems);
    printf("[L2]  above_elems=%zu (2.0xL2)  below_elems=%zu (0.05xL2)  persistingL2MaxBytes=%zu\n",
           g_topo.above_elems, g_topo.below_elems, g_topo.persistingL2MaxBytes);
    init_flush_buf();

    printf("\n[§2b] CLOCK\n");
    warmup_and_clock();

    // Build main victim chase array once; reused by DCE probe and ladder
    printf("\n[F1] DCE PROBE\n");
    {
        ChaseArr main_ca = chase_fill(g_topo.victim_elems);
        dce_probe_check(main_ca);
        cudaFree(main_ca.d);
    }

    printf("\n[§3] LADDER\n");
    if (no_ladder) {
        printf("ladder skipped (--no-ladder); victim_elems from --victim-mb, latency reference from --cal-input\n");
    } else {
        ladder();
        g_topo.hbm_lat = measure_hbm_latency();
    }
    printf("latency reference (ladder / cal-input): l2_lat=%.1f cyc  hbm_lat=%.1f cyc\n",
           g_topo.l2_lat, g_topo.hbm_lat);

    // [Rev15] Ambient probe runs here, BEFORE the latency verdict and rho_confirm, so its
    // fallback can feed S11.4b (rho_confirm reads g_topo).  Its medians come from 200 independent
    // fused warm+chase trials, so an L2 pollution sweep cannot corrupt them the way it can the ladder.
    printf("\n[§3b] AMBIENT PROBE (latency fallback source)\n");
    ambient_interference_measurement();

    bool latency_from_ambient = false;
    if (g_topo.hbm_lat >= 2.0 * g_topo.l2_lat) {
        push_verdict("S_LAT.1", "Latency reference separation", PASS,
            fmt("hbm %.0f vs l2 %.0f cyc (>= 2x)", g_topo.hbm_lat, g_topo.l2_lat));
    } else if (g_amb_frac < 0.10) {
        // HAMILTON: a 3-sample L2 cluster (frac 1.5%) is outlier noise, not an L2 reference.
        // Gate on hit fraction so a tiny cluster cannot become l2_lat.
        push_verdict("S_LAT.1", "Latency reference separation", WARN,
            fmt("ambient fallback rejected: L2 hit fraction too low (%.1f%%); "
                "need exclusive GPU for valid l2_lat measurement", 100.0 * g_amb_frac));
    } else if (g_amb_l2 > 0.0 && g_amb_hbm >= 2.0 * g_amb_l2) {
        g_topo.l2_lat  = g_amb_l2;
        g_topo.hbm_lat = g_amb_hbm;
        latency_from_ambient = true;
        push_verdict("S_LAT.1", "Latency reference separation", PASS,
            fmt("ambient fallback applied: l2=%.0f hbm=%.0f (%.2fx); ladder reference rejected",
                g_topo.l2_lat, g_topo.hbm_lat, g_topo.hbm_lat / g_topo.l2_lat));
    } else {
        push_verdict("S_LAT.1", "Latency reference separation", WARN,
            fmt("ladder (%.0f/%.0f) and ambient (%.0f/%.0f) both < 2x; S11.4b will skip",
                g_topo.hbm_lat, g_topo.l2_lat, g_amb_hbm, g_amb_l2));
    }

    printf("\n[INTERFERENCE CONTEXT]\n");
    printf("  L2 total        = %.1f MB\n", g_topo.l2_bytes / 1048576.0);
    printf("  victim          = %.2f MB  (%.1f%% of L2)\n",
           g_topo.victim_elems * 4.0 / 1048576.0,
           100.0 * g_topo.victim_elems * 4.0 / g_topo.l2_bytes);
    printf("  L2 free for agg = %.2f MB  (L2 - victim)\n",
           (g_topo.l2_bytes - g_topo.victim_elems * sizeof(uint32_t)) / 1048576.0);
    printf("  l2_lat          = %.0f cyc  (%.1f ns at %.3f GHz)\n",
           g_topo.l2_lat, g_topo.l2_lat / g_ghz, g_ghz);
    printf("  hbm_lat         = %.0f cyc  (%.1f ns at %.3f GHz)\n",
           g_topo.hbm_lat, g_topo.hbm_lat / g_ghz, g_ghz);
    printf("  evict threshold = %.0f cyc  = (l2+hbm)/2\n",
           (g_topo.l2_lat + g_topo.hbm_lat) / 2.0);
    printf("  W_interference (prior Rev16): GPU5~9.6 MB  GPU2~10.9 MB  (onset bisection, passive regime)\n");
    printf("  active regime   = Rev17 (full traversal, victim re-reads all %.2f MB each round)\n",
           g_topo.victim_elems * 4.0 / 1048576.0);
    printf("  null evict floor will appear at S11.4b.null (expect <0.10 if far-hit theory holds)\n");

    // SM clock at calibration.  Every later latency is normalised to this value.
    g_cal_sm_hz = host_read_sm_clock();
    printf("[cal] SM clock at calibration: %.1f MHz (%.4g Hz).  Expected near 1980 MHz for H100 SXM.\n",
           g_cal_sm_hz / 1e6, g_cal_sm_hz);
    if (g_cal_sm_hz < 1000e6)
        printf("[cal] WARN: calibration clock below 1000 MHz; the GPU was likely at idle clocks.\n");
    cal_f64("cal_sm_clock_hz", g_cal_sm_hz);

    // Emitted once, after the decision, so the JSON holds the values actually used for S11.4b.
    cal_f64("l2_lat_cyc",  g_topo.l2_lat);
    cal_f64("hbm_lat_cyc", g_topo.hbm_lat);
    cal_bool("latency_ref_from_ambient", latency_from_ambient);
    cal_write(false);

    printf("\n[§4] PARTITION PROBE\n");
    partition_probe();

    printf("\n[§5] BANDWIDTH\n");
    bandwidth();

    printf("\n[§6] OCCUPANCY CENSUS\n");
    occupancy_census();

    if (do_smem) {
        printf("\n[§7] SHARED-MEMORY LADDER\n");
        smem_ladder();
    }

    printf("\n[§8] DISPATCH SURFACE\n");
    dispatch_surface();

    printf("\n[§9] GREEN SECTION\n");
    green_section();

    printf("\n[§10] RHO_CONFIRM\n");
    rho_confirm();

    printf("\n[§11] MODEL\n");
    model();

    printf("\n[§12] FINAL REPORT\n");
    final_report();

    printf("\n[§13] REV12 ADDITIONS\n");
    elvinger_figure3_replication();
    s12_extended_mechanism();
    // [Rev15] ambient_interference_measurement() moved earlier (latency block in main), so its
    // fallback can feed S11.4b.  It is no longer run here; running it twice would double the output.

    r7_close();   // r7
    free_green();
    free_flush_buf();
    cal_close();
    return 0;
}
//check