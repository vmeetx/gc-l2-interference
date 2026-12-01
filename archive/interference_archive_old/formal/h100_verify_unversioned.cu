// =============================================================================
// h100_verify.cu  —  delta-bench unified hardware verification harness
// Single translation unit. Run once, get everything.
//
// DESIGN RULE FOR THIS FILE
//   Nothing here asserts a number. Every subsystem measures, classifies into a
//   qualitative regime, and states its own confidence. A wrong prior degrades a
//   verdict to UNCERTAIN; it never aborts the run and never silently passes.
//   This is a mental-model verifier, not a unit test.
//
// HARDWARE AGNOSTICISM
//   Zero architecture constants are hardcoded. Every size, grid, thread count,
//   and threshold is derived at runtime from cudaDeviceProp or from an earlier
//   section's measurement. The same binary compiled -arch=sm_86 must run and
//   produce a valid (differently-shaped) calibration on GA107.
//   Where a Hopper-only API is used (green contexts) it is probed, not assumed,
//   and a labelled fallback path exists.
//
// FUTURE FILE SPLIT (each §N becomes its own file; dependencies are one-way down)
//   §0  common.h          util, stats, error handling, CLI
//   §1  topology.cu       device property dump + derived budget
//   §2  chase.cu          Sattolo cycle construction (host) + chase kernels
//   §3  l2_ladder.cu      N-point working-set sweep, tier discovery
//   §4  partition.cu      per-access latency histogram, near/far bimodality
//   §5  bandwidth.cu      achieved HBM read bandwidth
//   §6  occupancy.cu      empirical resident-warp ceiling
//   §7  smem.cu           dynamic SMEM reconfiguration ladder
//   §8  dispatch.cu       dispatch cost surface D(g,s)
//   §9  greenctx.cu       SM-partitioned stream pair + probe
//   §10 rho_confirm.cu    delta measurement, both persistence and concurrent
//   §11 model.cu          three-level Little's Law prediction + ratio
//   §12 emit.cu           JSON / CSV writers, verdict table
//
// COMPILE
//   nvcc -O2 -arch=sm_90 -std=c++17 h100_verify.cu -o h100_verify -lcuda
//   (-lcuda required: driver API used for green contexts)
// =============================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// =============================================================================
// §0  COMMON  — util, stats, CLI, error handling
// =============================================================================

#define CK(x) do {                                                             \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "[FATAL] CUDA %s  at %s:%d\n",                         \
                cudaGetErrorString(_e), __FILE__, __LINE__);                   \
        exit(1);                                                               \
    }                                                                          \
} while (0)

// Soft check: records failure, returns status, never exits. Used for anything
// that is allowed to be unsupported on a given architecture.
#define SOFT(x, flagptr, what) do {                                            \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "  [soft-fail] %s : %s\n", what,                       \
                cudaGetErrorString(_e));                                       \
        *(flagptr) = 0;                                                        \
        cudaGetLastError();                                                    \
    }                                                                          \
} while (0)

static int   g_quick   = 0;    // --quick : smaller sample counts
static FILE *g_json    = NULL;

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

typedef struct { double p05, p50, p95, mean, sd, cv, min, max; int n; } Stat;

static Stat stats_of(const double *v, int n) {
    Stat s; memset(&s, 0, sizeof(s)); s.n = n;
    if (n <= 0) return s;
    double *t = (double *)malloc((size_t)n * sizeof(double));
    memcpy(t, v, (size_t)n * sizeof(double));
    qsort(t, (size_t)n, sizeof(double), cmp_d);
    s.min = t[0]; s.max = t[n - 1];
    s.p05 = t[(int)(0.05 * n)];
    s.p50 = t[n / 2];
    s.p95 = t[(int)(0.95 * (n - 1))];
    double sum = 0, sq = 0;
    for (int i = 0; i < n; i++) { sum += t[i]; sq += t[i] * t[i]; }
    s.mean = sum / n;
    double var = sq / n - s.mean * s.mean;
    s.sd = var > 0 ? sqrt(var) : 0.0;
    s.cv = s.mean > 0 ? s.sd / s.mean : 0.0;
    free(t);
    return s;
}

// Qualitative confidence band driven by dispersion, not by an absolute number.
// This is the core of "does not snap in half if a number is slightly wrong".
static const char *confidence_of(double cv) {
    if (cv < 0.05) return "HIGH";
    if (cv < 0.15) return "MEDIUM";
    if (cv < 0.40) return "LOW";
    return "UNUSABLE";
}

// Largest-gap split on a sorted sample. Returns index of first element of the
// upper cluster, and the gap ratio (gap / overall spread). Used for tier and
// bimodality discovery without assuming where the boundary should be.
static int largest_gap_split(const double *sorted, int n, double *gap_ratio) {
    *gap_ratio = 0.0;
    if (n < 4) return -1;
    double span = sorted[n - 1] - sorted[0];
    if (span <= 0) return -1;
    int best = -1; double bestgap = 0;
    for (int i = 1; i < n; i++) {
        double g = sorted[i] - sorted[i - 1];
        if (g > bestgap) { bestgap = g; best = i; }
    }
    *gap_ratio = bestgap / span;
    return best;
}

static void banner(const char *s) {
    printf("\n");
    printf("================================================================\n");
    printf(" %s\n", s);
    printf("================================================================\n");
}
static void sub(const char *s) { printf("\n  -- %s --\n", s); }

// =============================================================================
// §1  TOPOLOGY  — read the device, derive every budget used downstream
// =============================================================================

typedef struct {
    cudaDeviceProp prop;
    int    dev;
    int    sm_count;
    int    warp_slots_per_sm;     // derived, NOT assumed
    size_t l2_bytes;
    size_t smem_per_sm;
    size_t smem_optin_max;        // max dynamic smem per block, from runtime
    int    max_threads_per_block;
    double sm_clock_ghz_nominal;
    size_t free_mem, total_mem;
    // derived working-set budget — all as multiples of L2, hardware agnostic
    size_t ws_victim_bytes;
    size_t ws_stressor_above_bytes;
    size_t ws_stressor_below_bytes;
    size_t bw_array_bytes;
} Topo;

static Topo g_topo;

static void section_topology(Topo *T) {
    banner("SECTION 1 — DEVICE TOPOLOGY (ground truth from runtime)");

    CK(cudaGetDevice(&T->dev));
    CK(cudaGetDeviceProperties(&T->prop, T->dev));
    CK(cudaMemGetInfo(&T->free_mem, &T->total_mem));

    T->sm_count             = T->prop.multiProcessorCount;
    T->warp_slots_per_sm    = T->prop.maxThreadsPerMultiProcessor / T->prop.warpSize;
    T->l2_bytes             = (size_t)T->prop.l2CacheSize;
    T->smem_per_sm          = (size_t)T->prop.sharedMemPerMultiprocessor;
    T->smem_optin_max       = (size_t)T->prop.sharedMemPerBlockOptin;
    T->max_threads_per_block= T->prop.maxThreadsPerBlock;
    T->sm_clock_ghz_nominal = T->prop.clockRate / 1.0e6;

    printf("  device                  : %s\n", T->prop.name);
    printf("  compute capability      : sm_%d%d\n", T->prop.major, T->prop.minor);
    printf("  SM count                : %d\n", T->sm_count);
    printf("  warp size               : %d\n", T->prop.warpSize);
    printf("  max threads / SM        : %d  -> %d warp slots/SM (DERIVED)\n",
           T->prop.maxThreadsPerMultiProcessor, T->warp_slots_per_sm);
    printf("  max threads / block     : %d\n", T->max_threads_per_block);
    printf("  L2 cache                : %.2f MB\n", T->l2_bytes / 1048576.0);
    printf("  SMEM / SM               : %.1f KB\n", T->smem_per_sm / 1024.0);
    printf("  SMEM / block (opt-in)   : %.1f KB\n", T->smem_optin_max / 1024.0);
    printf("  nominal SM clock        : %.0f MHz\n", T->sm_clock_ghz_nominal * 1000.0);
    printf("  memory bus width        : %d bit\n", T->prop.memoryBusWidth);
    printf("  memory clock            : %d kHz\n", T->prop.memoryClockRate);
    printf("  global mem free/total   : %.1f / %.1f GB\n",
           T->free_mem / 1073741824.0, T->total_mem / 1073741824.0);
    printf("  concurrent kernels      : %s\n", T->prop.concurrentKernels ? "yes" : "NO");
    printf("  cooperative launch      : %s\n", T->prop.cooperativeLaunch ? "yes" : "no");

    double peak_bw = 0;
    if (T->prop.memoryClockRate > 0 && T->prop.memoryBusWidth > 0)
        peak_bw = 2.0 * T->prop.memoryClockRate * 1e3
                * (T->prop.memoryBusWidth / 8.0) / 1e9;
    if (peak_bw > 0) printf("  theoretical peak BW     : %.0f GB/s\n", peak_bw);
    else             printf("  theoretical peak BW     : UNREPORTED by runtime "
                            "(driver returns 0) — percentage will be omitted\n");

    // ---- derived working-set budget, expressed only as fractions of L2 -------
    // Rationale, architecture independent:
    //   victim  = 0.25 * L2  -> comfortably resident, far from any cliff
    //   above   = 2.00 * L2  -> pigeonhole: every L2 line must be evicted
    //   below   = 0.05 * L2  -> cannot evict the victim; false-positive control
    T->ws_victim_bytes          = (size_t)(0.25 * T->l2_bytes);
    T->ws_stressor_above_bytes  = (size_t)(2.00 * T->l2_bytes);
    T->ws_stressor_below_bytes  = (size_t)(0.05 * T->l2_bytes);
    T->bw_array_bytes           = (size_t)(4.00 * T->l2_bytes);

    // memory-pressure guard: never allocate past ~40% of free memory in total
    size_t budget = (size_t)(0.40 * (double)T->free_mem);
    size_t want = T->ws_victim_bytes + T->ws_stressor_above_bytes
                + T->ws_stressor_below_bytes + T->bw_array_bytes;
    if (want > budget) {
        double scale = (double)budget / (double)want;
        T->ws_stressor_above_bytes = (size_t)(T->ws_stressor_above_bytes * scale);
        T->bw_array_bytes          = (size_t)(T->bw_array_bytes * scale);
        printf("  [guard] scaled working sets by %.2f to fit memory budget\n", scale);
    }
    // align everything to uint32 nodes
    T->ws_victim_bytes         &= ~(size_t)3;
    T->ws_stressor_above_bytes &= ~(size_t)3;
    T->ws_stressor_below_bytes &= ~(size_t)3;
    T->bw_array_bytes          &= ~(size_t)3;

    printf("\n  DERIVED BUDGET (all as fractions of measured L2):\n");
    printf("    victim WS            : %8.2f MB  (0.25 x L2)\n",
           T->ws_victim_bytes / 1048576.0);
    printf("    stressor ABOVE WS    : %8.2f MB  (2.00 x L2)\n",
           T->ws_stressor_above_bytes / 1048576.0);
    printf("    stressor BELOW WS    : %8.2f MB  (0.05 x L2)\n",
           T->ws_stressor_below_bytes / 1048576.0);
    printf("    bandwidth array      : %8.2f MB  (4.00 x L2)\n",
           T->bw_array_bytes / 1048576.0);

    if (!T->prop.concurrentKernels)
        printf("\n  [WARN] device reports no concurrent kernel support — "
               "section 10 concurrent mode will be skipped.\n");
}

// =============================================================================
// §2  CHASE  — Sattolo cycle (host) + pointer-chase kernels
// =============================================================================
//
// WHY SATTOLO AND NOT FISHER-YATES
//   Fisher-Yates (j = rand() % (i+1)) yields a permutation with O(log n) cycles
//   and expected shortest cycle ~sqrt(n). A chase entering a short cycle never
//   leaves it: on a 12.5M-node array the effective working set collapses to
//   ~3500 nodes (~14 KB) and EVERY cliff in the sweep becomes invisible.
//   Sattolo (j = rand() % i, strict) yields exactly one n-cycle. Mandatory.
//   This was a real, late-caught failure on GA107. Do not "simplify" it back.
//
// WHY ld.global.cg
//   .ca caches at all levels; for any working set that fits L1 the probe reads
//   L1 latency and the L2 ladder is flat. .cg caches at global (L2) level only,
//   bypassing L1, which is the only way to see the L2 tier structure.
//   NOTE: on consumer silicon (GA107) .cg and .cv were empirically identical —
//   the hint was not honoured. Datacenter silicon is where this is meaningful,
//   which is one of the reasons this run matters.
//
// WHY A SINK WRITE
//   The chase index returns to its start after exactly n steps (cycle property).
//   The compiler can prove the loop result is dead and delete the entire loop —
//   this happened, and was confirmed by SASS showing zero LDG instructions.
//   An st.global.wt of a value data-dependent on the loop makes it observable.
//   .wt is write-through: it does not pollute the L2 read lines being measured.
// =============================================================================

static void build_sattolo_cycle(uint32_t *arr, uint32_t n, unsigned seed) {
    for (uint32_t i = 0; i < n; i++) arr[i] = i;
    srand(seed);
    // Sattolo: strict j < i. One cycle of length exactly n, guaranteed.
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)((double)rand() / ((double)RAND_MAX + 1.0) * i);
        uint32_t t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    }
    // Convert the permutation into a successor array: arr[v] = next node after v
    uint32_t *succ = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0; i + 1 < n; i++) succ[arr[i]] = arr[i + 1];
    succ[arr[n - 1]] = arr[0];
    memcpy(arr, succ, (size_t)n * sizeof(uint32_t));
    free(succ);
}

// Host-side verification that the cycle really is a single n-cycle.
// Cheap insurance against a silently reintroduced Fisher-Yates.
static int verify_single_cycle(const uint32_t *succ, uint32_t n) {
    uint32_t idx = 0, steps = 0;
    do { idx = succ[idx]; steps++; } while (idx != 0 && steps <= n + 1);
    return (idx == 0 && steps == n);
}

__device__ __forceinline__ uint32_t dev_smid(void) {
    uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s;
}

// Bulk residency primer: streams the whole array in parallel so that, if it
// fits in L2, it is resident before the latency probe begins. Fast (bandwidth
// bound) where a single-thread full traversal would take seconds.
__global__ void k_prime(const uint32_t *__restrict__ a, size_t n, uint32_t *sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (; i < n; i += stride) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a + i) : "memory");
        acc ^= v;
    }
    if (acc == 0xFFFFFFFFu) sink[0] = acc;   // never true; keeps acc live
}

// Blocked p-chase: K dependent loads timed as one block. Returns ns for the
// whole block; host divides by K. Start index is randomised per measurement so
// consecutive measurements traverse different segments of the cycle, which
// denies the L2 hardware prefetcher a repeating pattern to train on.
// (.cg bypasses L1. It does NOT suppress L2 prefetch. This randomisation does.)
__global__ void k_chase_block(const uint32_t *__restrict__ a, uint32_t n,
                              uint32_t steps, const uint32_t *starts, int n_meas,
                              uint64_t *out_ns, uint32_t *out_smid, uint32_t *sink) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint32_t acc = 0;
    for (int m = 0; m < n_meas; m++) {
        uint32_t idx = starts[m] % n;
        uint64_t t0, t1;
        asm volatile("bar.sync 0;");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        for (uint32_t s = 0; s < steps; s++)
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(idx) : "l"(a + idx) : "memory");
        asm volatile("bar.sync 0;");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
        acc ^= idx;
        asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(sink), "r"(acc) : "memory");
        out_ns[m]   = t1 - t0;
        out_smid[m] = dev_smid();
    }
}

// Fine-grained p-chase: times EACH load individually. Required for §4, where
// the question is whether a single SM's access latency distribution is bimodal
// (near-partition vs far-partition L2) rather than what its mean is.
// Timer-read overhead is measured separately and subtracted by the host.
__global__ void k_chase_fine(const uint32_t *__restrict__ a, uint32_t n,
                             uint32_t start, int n_meas,
                             uint64_t *out_ns, uint32_t *out_smid, uint32_t *sink) {
    if (threadIdx.x != 0) return;
    uint32_t idx = start % n;
    uint32_t acc = 0;
    // untimed lead-in so the measurement does not capture the cold first touch
    for (int i = 0; i < 64; i++)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(a + idx) : "memory");
    for (int m = 0; m < n_meas; m++) {
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(a + idx) : "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
        out_ns[m] = t1 - t0;
        acc ^= idx;
    }
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(sink), "r"(acc) : "memory");
    out_smid[0] = dev_smid();
}

// Null-timer kernel: measures the cost of the globaltimer read pair itself,
// so §4 can subtract it. Without this, a ~30 ns read overhead is indistinguish-
// able from a real latency tier at the low end.
__global__ void k_timer_overhead(int n_meas, uint64_t *out_ns) {
    if (threadIdx.x != 0) return;
    for (int m = 0; m < n_meas; m++) {
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        asm volatile("" ::: "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
        out_ns[m] = t1 - t0;
    }
}

// Clock-rate probe: ties %clock64 (SM cycles) to %globaltimer (ns) so cycle
// figures can be reported without trusting prop.clockRate, which reports the
// nominal boost clock and not what the part is actually doing right now.
__global__ void k_clock_probe(int iters, uint64_t *out_cycles, uint64_t *out_ns,
                              float *sink) {
    if (threadIdx.x != 0) return;
    float a = 1.0001f;
    uint64_t c0, c1, n0, n1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n0) :: "memory");
    asm volatile("mov.u64 %0, %%clock64;"     : "=l"(c0) :: "memory");
    for (int i = 0; i < iters; i++) a = __fmaf_rn(a, 0.999999f, 0.000001f);
    asm volatile("mov.u64 %0, %%clock64;"     : "=l"(c1) :: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(n1) :: "memory");
    *out_cycles = c1 - c0;
    *out_ns     = n1 - n0;
    sink[0] = a;
}

// L2 flush: writes a buffer sized 2x L2 so that every L2 line is displaced.
// Size derived at runtime. A hardcoded constant that is adequate on one part
// (16 MB vs a 1.5 MB L2) leaves most of a 50 MB L2 untouched on another.
__global__ void k_flush(uint32_t *buf, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) buf[i] = (uint32_t)i;
}

// =============================================================================
// §2b  CLOCK + SANITY GATE
// =============================================================================

//For Llama-3-8B GQA (8 KV heads, head_dim=128, BF16) at seq=2048, batch=16:
// WS = 16 × 8 × 128 × 2048 × 2 = 67 MB
// haha 67



typedef struct {
    double ghz_start, ghz_end, drift_pct;
    double timer_overhead_ns;
    const char *verdict;
} ClockState;

static ClockState g_clock;

static double measure_clock_ghz(void) {
    uint64_t *d_c, *d_n, h_c, h_n; float *d_s;
    CK(cudaMalloc(&d_c, sizeof(uint64_t)));
    CK(cudaMalloc(&d_n, sizeof(uint64_t)));
    CK(cudaMalloc(&d_s, sizeof(float)));
    double best = 0;
    for (int r = 0; r < 5; r++) {
        k_clock_probe<<<1, 32>>>(2000000, d_c, d_n, d_s);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&h_c, d_c, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_n, d_n, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        if (h_n > 0) { double g = (double)h_c / (double)h_n; if (g > best) best = g; }
    }
    CK(cudaFree(d_c)); CK(cudaFree(d_n)); CK(cudaFree(d_s));
    return best;   // cycles per ns == GHz
}

static void section_clock_and_warmup(Topo *T) {
    banner("SECTION 2 — CLOCK STATE, WARMUP, TIMER CALIBRATION");

    sub("warmup (force boost clock before any measurement)");
    // A part at idle clock measures a different machine than a part at boost.
    // On WSL/GA107 this was a 10x difference (210 MHz idle vs 2100 MHz boost).
    // Datacenter parts idle less aggressively but PBS-allocated nodes can be cold.
    {
        uint32_t *d_tmp; size_t n = 8u << 20;
        CK(cudaMalloc(&d_tmp, n * sizeof(uint32_t)));
        for (int i = 0; i < 40; i++)
            k_flush<<<T->sm_count * 4, 256>>>(d_tmp, n);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_tmp));
    }
    g_clock.ghz_start = measure_clock_ghz();
    printf("    measured SM clock (start) : %.0f MHz  (nominal reports %.0f MHz)\n",
           g_clock.ghz_start * 1000.0, T->sm_clock_ghz_nominal * 1000.0);
    if (T->sm_clock_ghz_nominal > 0) {
        double r = g_clock.ghz_start / T->sm_clock_ghz_nominal;
        printf("    measured / nominal        : %.2f  %s\n", r,
               r < 0.60 ? "<-- part is NOT boosting; everything downstream is "
                          "clock-suppressed. Investigate before trusting cycles."
                        : "(acceptable)");
    }

    sub("globaltimer read overhead");
    {
        int N = 2000;
        uint64_t *d_o = NULL, *h_o = (uint64_t *)malloc(N * sizeof(uint64_t));
        CK(cudaMalloc(&d_o, N * sizeof(uint64_t)));
        k_timer_overhead<<<1, 32>>>(N, d_o);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_o, d_o, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        qsort(h_o, N, sizeof(uint64_t), cmp_u64);
        g_clock.timer_overhead_ns = (double)h_o[N / 2];
        printf("    timer pair overhead P50   : %.1f ns   (P95 %.1f, min %.1f)\n",
               g_clock.timer_overhead_ns, (double)h_o[(int)(0.95 * N)], (double)h_o[0]);
        printf("    -> subtracted from per-access latencies in Section 4\n");
        if (g_clock.timer_overhead_ns <= 0)
            printf("    [WARN] zero/negative overhead: globaltimer resolution may be "
                   "coarser than a single load. Section 4 bimodality will be UNCERTAIN.\n");
        CK(cudaFree(d_o)); free(h_o);
    }
}

// =============================================================================
// §3  L2 LADDER  — working-set sweep, tier discovery by gap, not by constant
// =============================================================================
//
// WHAT THIS REPLACES
//   The previous calibration classified latency with hardcoded cycle bands
//   ("<300 = L1 hit, <500 = L2 hit, ...") derived from one part. Those bands are
//   wrong on any other part and wrong on the same part at a different clock.
//   Here the tiers are DISCOVERED: the sweep produces a latency-vs-working-set
//   curve, and plateaus are found by gap analysis on the sorted latencies.
//
// WHAT THE SHAPE TELLS US (the actual hypothesis under test)
//   A single-partition L2 (GA107) produces a TWO-plateau ladder: resident, miss.
//   A split L2 (GH100 is documented as two partitions) should produce a THREE-
//   plateau ladder: near-resident, near-miss/far-resident, full miss. If we see
//   two plateaus on H100, the two-partition mental model is wrong or the probe
//   cannot resolve it from a single SM. Either outcome is a finding; neither
//   aborts the run.
// =============================================================================

#define MAX_SWEEP 24

typedef struct {
    int    n_points;
    double frac[MAX_SWEEP];        // working set as multiple of L2
    double mb[MAX_SWEEP];
    double ns_per_node[MAX_SWEEP];
    double cyc_per_node[MAX_SWEEP];
    double cv[MAX_SWEEP];
    int    tier[MAX_SWEEP];        // assigned tier id after discovery
    int    n_tiers;
    double tier_ns[8];             // representative ns of each discovered tier
    double cliff_frac[8];          // L2-fraction at which each tier transition begins
    int    n_cliffs;
    const char *shape_verdict;
} Ladder;

static Ladder g_ladder;

static void section_l2_ladder(Topo *T, Ladder *L) {
    banner("SECTION 3 — L2 LATENCY LADDER (working-set sweep)");

    // Sweep expressed purely as multiples of measured L2. Dense through the
    // region where a split-L2 part should show its intermediate plateau
    // (roughly 0.4x to 1.0x of total L2), sparse elsewhere.
    const double fr[] = {0.01, 0.03, 0.06, 0.10, 0.16, 0.24, 0.32, 0.40,
                         0.46, 0.52, 0.58, 0.64, 0.72, 0.80, 0.88, 0.96,
                         1.10, 1.30, 1.60, 2.00};
    L->n_points = (int)(sizeof(fr) / sizeof(fr[0]));
    if (L->n_points > MAX_SWEEP) L->n_points = MAX_SWEEP;

    const uint32_t STEPS  = g_quick ? 2048 : 4096;
    const int      N_MEAS = g_quick ? 12 : 24;
    const int      DROP   = 4;      // discard warm-in measurements

    printf("  probe: %u dependent .cg loads per measurement, %d measurements,\n",
           STEPS, N_MEAS);
    printf("         first %d discarded, median reported. Randomised start each time.\n", DROP);
    printf("  footprint touched per measurement: ~%.0f KB (negligible vs L2) — the\n",
           STEPS * 128.0 / 1024.0);
    printf("         probe itself cannot make a large array look resident.\n\n");

    printf("    frac(L2)   size(MB)   ns/node   cyc/node      CV   conf\n");
    printf("    --------   --------   -------   --------   -----   ----\n");

    // flush buffer sized from runtime L2, not a constant
    size_t flush_n = (2 * T->l2_bytes) / sizeof(uint32_t);
    uint32_t *d_flush = NULL;
    CK(cudaMalloc(&d_flush, flush_n * sizeof(uint32_t)));

    uint32_t *d_sink = NULL;
    CK(cudaMalloc(&d_sink, sizeof(uint32_t) * 4));

    uint32_t *h_starts = (uint32_t *)malloc(N_MEAS * sizeof(uint32_t));
    uint32_t *d_starts = NULL;
    CK(cudaMalloc(&d_starts, N_MEAS * sizeof(uint32_t)));
    uint64_t *d_ns = NULL, *h_ns = (uint64_t *)malloc(N_MEAS * sizeof(uint64_t));
    uint32_t *d_sm = NULL;
    CK(cudaMalloc(&d_ns, N_MEAS * sizeof(uint64_t)));
    CK(cudaMalloc(&d_sm, N_MEAS * sizeof(uint32_t)));

    for (int p = 0; p < L->n_points; p++) {
        size_t bytes = (size_t)(fr[p] * (double)T->l2_bytes) & ~(size_t)3;
        if (bytes < 4096) bytes = 4096;
        uint32_t n_nodes = (uint32_t)(bytes / sizeof(uint32_t));

        L->frac[p] = fr[p];
        L->mb[p]   = bytes / 1048576.0;

        uint32_t *h_a = (uint32_t *)malloc(bytes);
        if (!h_a) { printf("    [skip] host alloc failed at %.2f MB\n", L->mb[p]); 
                    L->ns_per_node[p] = -1; continue; }
        build_sattolo_cycle(h_a, n_nodes, 1469u + (unsigned)p);

        if (p == 0 && !verify_single_cycle(h_a, n_nodes))
            printf("    [FATAL-LOGIC] cycle verification FAILED — permutation is not a\n"
                   "                  single n-cycle. Every number below is invalid.\n");

        uint32_t *d_a = NULL;
        if (cudaMalloc(&d_a, bytes) != cudaSuccess) {
            printf("    [skip] device alloc failed at %.2f MB\n", L->mb[p]);
            free(h_a); L->ns_per_node[p] = -1; cudaGetLastError(); continue;
        }
        CK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        free(h_a);

        // Flush L2 between sizes so each point starts from the same cache state.
        k_flush<<<T->sm_count * 4, 256>>>(d_flush, flush_n);
        CK(cudaDeviceSynchronize());

        // Prime: bring the array into L2 if it fits.
        k_prime<<<T->sm_count * 4, 256>>>(d_a, n_nodes, d_sink);
        CK(cudaDeviceSynchronize());

        for (int m = 0; m < N_MEAS; m++) h_starts[m] = (uint32_t)rand();
        CK(cudaMemcpy(d_starts, h_starts, N_MEAS * sizeof(uint32_t),
                      cudaMemcpyHostToDevice));

        k_chase_block<<<1, 32>>>(d_a, n_nodes, STEPS, d_starts, N_MEAS,
                                 d_ns, d_sm, d_sink);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ns, d_ns, N_MEAS * sizeof(uint64_t), cudaMemcpyDeviceToHost));

        double per[MAX_SWEEP * 4];
        int k = 0;
        for (int m = DROP; m < N_MEAS; m++) per[k++] = (double)h_ns[m] / (double)STEPS;
        Stat s = stats_of(per, k);

        L->ns_per_node[p]  = s.p50;
        L->cv[p]           = s.cv;
        L->cyc_per_node[p] = s.p50 * g_clock.ghz_start;

        printf("    %8.2f   %8.2f   %7.1f   %8.1f   %5.3f   %s\n",
               fr[p], L->mb[p], s.p50, L->cyc_per_node[p], s.cv,
               confidence_of(s.cv));

        // Dead-code gate: a dependent .cg load cannot complete in a couple of ns.
        if (s.p50 < 5.0)
            printf("      ^^ [ELIMINATION SUSPECTED] %.1f ns/node is below any possible\n"
                   "         dependent-load latency. The chase loop was probably deleted.\n"
                   "         Verify: cuobjdump --dump-sass h100_verify | grep -c LDG\n", s.p50);

        CK(cudaFree(d_a));
    }

    CK(cudaFree(d_flush)); CK(cudaFree(d_sink)); CK(cudaFree(d_starts));
    CK(cudaFree(d_ns)); CK(cudaFree(d_sm));
    free(h_starts); free(h_ns);

    // ---- tier discovery: cluster the latencies, do not threshold them --------
    sub("tier discovery (plateaus found by gap analysis, no hardcoded bands)");

    double vals[MAX_SWEEP]; int idx_map[MAX_SWEEP]; int nv = 0;
    for (int p = 0; p < L->n_points; p++)
        if (L->ns_per_node[p] > 0) { vals[nv] = L->ns_per_node[p]; idx_map[nv] = p; nv++; }

    if (nv < 4) {
        L->shape_verdict = "INSUFFICIENT DATA";
        printf("    too few valid points to classify.\n");
        return;
    }

    double sorted[MAX_SWEEP];
    memcpy(sorted, vals, nv * sizeof(double));
    qsort(sorted, nv, sizeof(double), cmp_d);

    // Agglomerate: start each point in its own tier, merge neighbours whose
    // relative separation is under 15%. 15% is a dispersion-scale choice, not a
    // hardware constant; a tier that is genuinely distinct separates by far more.
    double tier_rep[8]; int tier_cnt[8]; int nt = 0;
    tier_rep[0] = sorted[0]; tier_cnt[0] = 1; nt = 1;
    for (int i = 1; i < nv; i++) {
        double rel = (sorted[i] - tier_rep[nt - 1]) / tier_rep[nt - 1];
        if (rel < 0.15 && nt > 0) {
            tier_rep[nt - 1] = (tier_rep[nt - 1] * tier_cnt[nt - 1] + sorted[i])
                             / (tier_cnt[nt - 1] + 1);
            tier_cnt[nt - 1]++;
        } else if (nt < 8) {
            tier_rep[nt] = sorted[i]; tier_cnt[nt] = 1; nt++;
        }
    }
    L->n_tiers = nt;
    for (int i = 0; i < nt; i++) L->tier_ns[i] = tier_rep[i];

    printf("    discovered %d latency tier(s):\n", nt);
    for (int i = 0; i < nt; i++) {
        double cyc = tier_rep[i] * g_clock.ghz_start;
        printf("      tier %d : %7.1f ns  (~%5.0f cycles)  %2d of %d sweep points\n",
               i, tier_rep[i], cyc, tier_cnt[i], nv);
    }

    // assign each sweep point to its nearest tier, then find transitions
    for (int p = 0; p < L->n_points; p++) {
        L->tier[p] = -1;
        if (L->ns_per_node[p] <= 0) continue;
        int best = 0; double bd = 1e30;
        for (int i = 0; i < nt; i++) {
            double d = fabs(L->ns_per_node[p] - tier_rep[i]);
            if (d < bd) { bd = d; best = i; }
        }
        L->tier[p] = best;
    }
    L->n_cliffs = 0;
    int prev = -1;
    for (int p = 0; p < L->n_points; p++) {
        if (L->tier[p] < 0) continue;
        if (prev >= 0 && L->tier[p] > prev && L->n_cliffs < 8)
            L->cliff_frac[L->n_cliffs++] = L->frac[p];
        if (L->tier[p] >= 0) prev = L->tier[p];
    }

    printf("    tier transitions (cliffs) at working set =\n");
    if (L->n_cliffs == 0) printf("      (none detected — curve is flat)\n");
    for (int i = 0; i < L->n_cliffs; i++)
        printf("      cliff %d : %.2f x L2  (%.2f MB)\n", i, L->cliff_frac[i],
               L->cliff_frac[i] * T->l2_bytes / 1048576.0);

    // ---- qualitative verdict on the MENTAL MODEL ----------------------------
    sub("mental-model check: how many L2 levels does this part actually have?");
    if (nt <= 1) {
        L->shape_verdict = "FLAT — probe is not resolving the hierarchy";
        printf("    FLAT. One tier across a 200x working-set range is not physical.\n");
        printf("    Most likely causes, in order:\n");
        printf("      1. chase loop eliminated (check LDG count in SASS)\n");
        printf("      2. permutation is not a single cycle (Fisher-Yates regression)\n");
        printf("      3. .cg not honoured; everything served from L1\n");
        printf("    DO NOT proceed to Section 10 until this is resolved.\n");
    } else if (nt == 2) {
        L->shape_verdict = "TWO-LEVEL — resident / miss, no intermediate plateau";
        printf("    TWO-LEVEL ladder: resident and miss, nothing in between.\n");
        printf("    Consistent with a monolithic L2 (expected on GA107-class parts).\n");
        printf("    On a part documented as having a split L2, this means EITHER the\n");
        printf("    split is not visible from a single SM with a blocked probe, OR the\n");
        printf("    two-partition model needs revising. Section 4 is the tiebreaker:\n");
        printf("    a split L2 should still show a BIMODAL per-access distribution even\n");
        printf("    when the blocked mean shows one plateau.\n");
    } else if (nt == 3) {
        L->shape_verdict = "THREE-LEVEL — intermediate plateau present";
        printf("    THREE-LEVEL ladder. An intermediate plateau exists between fully\n");
        printf("    resident and fully missing. This is the signature a split L2 should\n");
        printf("    produce: near-resident, near-miss/far-resident, full miss.\n");
        printf("    CONSEQUENCE FOR THE MODEL: the two-level delta prediction\n");
        printf("      delta_pred = miss_frac * (T_dram - T_l2)/T_l2\n");
        printf("    is wrong in the intermediate band. Section 11 switches to the\n");
        printf("    three-level form automatically. This is a paper finding, not a bug.\n");
    } else {
        L->shape_verdict = "FOUR-PLUS LEVELS — richer than either model";
        printf("    %d tiers. More structure than either the two- or three-level model\n", nt);
        printf("    accounts for. Possible contributors: an L1 tier leaking through\n");
        printf("    (.cg not fully bypassing), sector/sub-partition effects, or clock\n");
        printf("    drift across the sweep. Cross-check the CV column: tiers separated\n");
        printf("    by less than their own dispersion are not real tiers.\n");
    }

    // dispersion honesty check
    double worst_cv = 0; for (int p = 0; p < L->n_points; p++)
        if (L->ns_per_node[p] > 0 && L->cv[p] > worst_cv) worst_cv = L->cv[p];
    printf("\n    worst-case per-point CV across sweep: %.3f (%s)\n",
           worst_cv, confidence_of(worst_cv));
    if (worst_cv > 0.25)
        printf("    [WARN] high dispersion. Tier separation below ~%.0f%% is not\n"
               "           distinguishable from noise on this run.\n", worst_cv * 100.0);
}

// =============================================================================
// §4  PARTITION PROBE  — is the per-access latency distribution bimodal?
// =============================================================================
//
// WHY THIS IS A SEPARATE EXPERIMENT FROM §3
//   A split L2 is homed by physical address. Any array spans both partitions, so
//   a single SM chasing a random cycle sees a MIXTURE of near and far accesses.
//   A blocked probe (§3) averages that mixture into one number and the split is
//   invisible. Only per-access timing can resolve it.
//
// WHY NOT PIN AN SM AND COMPARE SMs
//   Pinning via green contexts, then comparing SM means, tests the wrong thing:
//   it asks "is SM A faster than SM B", when the real structure is "does ONE SM
//   see two distinct latencies". Comparing SM means would show them all similar
//   (each sees the same mixture) and we would wrongly conclude no split exists.
//   This is the single most likely way to get a false negative here.
//
// WHAT A NEGATIVE RESULT MEANS
//   Unimodal at a working set that spans the whole L2 => the split-L2 model does
//   not hold for this part under this access pattern. That is reportable and it
//   simplifies Section 11 back to the two-level form.
// =============================================================================

typedef struct {
    int    valid;
    int    bimodal;
    double lo_mean, hi_mean, gap_ratio, hi_fraction;
    double overall_p50;
    const char *verdict;
} PartitionProbe;

static PartitionProbe g_part;

static void section_partition(Topo *T, PartitionProbe *P) {
    banner("SECTION 4 — L2 PARTITION STRUCTURE (per-access latency distribution)");

    memset(P, 0, sizeof(*P));

    // Working set chosen to sit just below total L2: large enough to span every
    // partition, small enough that misses do not dominate and swamp the split.
    size_t bytes = (size_t)(0.80 * (double)T->l2_bytes) & ~(size_t)3;
    uint32_t n_nodes = (uint32_t)(bytes / sizeof(uint32_t));
    int N = g_quick ? 2048 : 8192;

    printf("  working set : %.2f MB (0.80 x L2) — spans all partitions, mostly resident\n",
           bytes / 1048576.0);
    printf("  samples     : %d individually-timed dependent loads\n", N);
    printf("  method      : fine-grained p-chase, timer overhead subtracted\n\n");

    uint32_t *h_a = (uint32_t *)malloc(bytes);
    if (!h_a) { printf("  [skip] host allocation failed\n"); return; }
    build_sattolo_cycle(h_a, n_nodes, 20261013u);

    uint32_t *d_a = NULL;
    if (cudaMalloc(&d_a, bytes) != cudaSuccess) {
        printf("  [skip] device allocation failed\n"); free(h_a);
        cudaGetLastError(); return;
    }
    CK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    free(h_a);

    uint64_t *d_ns = NULL, *h_ns = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint32_t *d_sm = NULL, *d_sink = NULL;
    CK(cudaMalloc(&d_ns, (size_t)N * sizeof(uint64_t)));
    CK(cudaMalloc(&d_sm, sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    k_prime<<<T->sm_count * 4, 256>>>(d_a, n_nodes, d_sink);
    CK(cudaDeviceSynchronize());

    k_chase_fine<<<1, 32>>>(d_a, n_nodes, (uint32_t)rand(), N, d_ns, d_sm, d_sink);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_ns, d_ns, (size_t)N * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    double *lat = (double *)malloc((size_t)N * sizeof(double));
    int nk = 0;
    for (int i = 0; i < N; i++) {
        double v = (double)h_ns[i] - g_clock.timer_overhead_ns;
        if (v > 0) lat[nk++] = v;
    }
    if (nk < 64) {
        printf("  [skip] too few positive samples after overhead subtraction (%d).\n", nk);
        printf("         globaltimer resolution is too coarse to resolve a single load\n"
               "         on this part. Partition structure is UNRESOLVED, not absent.\n");
        P->verdict = "UNRESOLVED — timer resolution insufficient";
        goto cleanup;
    }

    qsort(lat, (size_t)nk, sizeof(double), cmp_d);
    P->overall_p50 = lat[nk / 2];

    // Trim the top 2%: a handful of samples are context-switch / TLB outliers
    // and would otherwise dominate the gap statistic.
    int ntrim = (int)(nk * 0.98);

    {
        double gr = 0;
        int split = largest_gap_split(lat, ntrim, &gr);
        P->gap_ratio = gr;
        if (split > 4 && split < ntrim - 4) {
            double lo = 0, hi = 0;
            for (int i = 0; i < split; i++) lo += lat[i];
            for (int i = split; i < ntrim; i++) hi += lat[i];
            P->lo_mean = lo / split;
            P->hi_mean = hi / (ntrim - split);
            P->hi_fraction = (double)(ntrim - split) / ntrim;
            P->valid = 1;
        }
    }

    sub("per-access latency distribution");
    printf("    p05 %7.1f ns | p25 %7.1f | p50 %7.1f | p75 %7.1f | p95 %7.1f ns\n",
           lat[(int)(0.05 * nk)], lat[(int)(0.25 * nk)], lat[nk / 2],
           lat[(int)(0.75 * nk)], lat[(int)(0.95 * nk)]);
    printf("    in cycles at measured clock: p50 ~%.0f, p95 ~%.0f\n",
           lat[nk / 2] * g_clock.ghz_start, lat[(int)(0.95 * nk)] * g_clock.ghz_start);

    // coarse histogram for eyeballing — 20 bins over p02..p98
    {
        double lo = lat[(int)(0.02 * nk)], hi = lat[(int)(0.98 * nk)];
        int bins[20]; memset(bins, 0, sizeof(bins));
        if (hi > lo) {
            for (int i = 0; i < nk; i++) {
                int b = (int)((lat[i] - lo) / (hi - lo) * 20.0);
                if (b >= 0 && b < 20) bins[b]++;
            }
            int mx = 1; for (int b = 0; b < 20; b++) if (bins[b] > mx) mx = bins[b];
            printf("\n    histogram (p02..p98):\n");
            for (int b = 0; b < 20; b++) {
                double c = lo + (hi - lo) * (b + 0.5) / 20.0;
                int w = (int)(48.0 * bins[b] / mx);
                printf("      %7.1f ns | ", c);
                for (int j = 0; j < w; j++) putchar('#');
                printf("  %d\n", bins[b]);
            }
        }
    }

    sub("mental-model check: one L2 latency or two?");
    if (!P->valid) {
        P->bimodal = 0;
        P->verdict = "UNIMODAL (no usable split point)";
        printf("    No usable split in the distribution.\n");
    } else {
        double sep = (P->hi_mean - P->lo_mean) / P->lo_mean;
        printf("    low  cluster mean : %7.1f ns  (~%.0f cycles)\n",
               P->lo_mean, P->lo_mean * g_clock.ghz_start);
        printf("    high cluster mean : %7.1f ns  (~%.0f cycles)\n",
               P->hi_mean, P->hi_mean * g_clock.ghz_start);
        printf("    separation        : %.0f%%   gap/span ratio: %.3f\n",
               sep * 100.0, P->gap_ratio);
        printf("    share in high mode: %.1f%%\n", P->hi_fraction * 100.0);

        // Qualitative decision. Bimodality is claimed only when the clusters are
        // separated by substantially more than the within-run dispersion AND the
        // minority mode holds a non-trivial share. A 2% tail is an outlier set,
        // not a cache partition.
        if (sep > 0.25 && P->gap_ratio > 0.10
            && P->hi_fraction > 0.10 && P->hi_fraction < 0.90) {
            P->bimodal = 1;
            P->verdict = "BIMODAL — two distinct L2 access latencies";
            printf("\n    BIMODAL. Two populations, separated by %.0f%%, with the slower\n",
                   sep * 100.0);
            printf("    mode holding %.0f%% of accesses.\n", P->hi_fraction * 100.0);
            printf("    CONSISTENT WITH a partitioned L2 where an SM sees near-partition\n");
            printf("    and far-partition latencies for the same array.\n");
            printf("    CONSEQUENCE: Section 11 uses the three-level delta model, and\n");
            printf("    delta_I measurements should eventually be conditioned on which\n");
            printf("    mode the victim's lines fall into. That conditioning is the\n");
            printf("    partition-conditioned methodology claim; this run establishes\n");
            printf("    only that the two modes EXIST and are separable.\n");
            printf("    NOT ESTABLISHED HERE: which physical partition is which, or the\n");
            printf("    SM-to-partition routing. That needs a pinned-SM address-sweep,\n");
            printf("    which is deliberately out of scope for this run.\n");
        } else {
            P->bimodal = 0;
            P->verdict = "UNIMODAL — single L2 access latency";
            printf("\n    UNIMODAL. Separation %.0f%% / minority share %.0f%% does not\n",
                   sep * 100.0, P->hi_fraction * 100.0);
            printf("    clear the bar for two distinct populations.\n");
            printf("    READ THIS CAREFULLY: unimodal here does not disprove a split L2.\n");
            printf("    It means a single-SM dependent-load probe at this working set\n");
            printf("    cannot separate the modes. Before concluding anything about the\n");
            printf("    hardware, re-run at a larger working set and check whether\n");
            printf("    Section 3 found an intermediate tier — the two results must\n");
            printf("    agree. If Section 3 says three tiers and this says unimodal,\n");
            printf("    the probe is the problem, not the hardware.\n");
        }
    }

cleanup:
    free(lat); free(h_ns);
    CK(cudaFree(d_a)); CK(cudaFree(d_ns)); CK(cudaFree(d_sm)); CK(cudaFree(d_sink));
}

// =============================================================================
// §5  BANDWIDTH  — achieved streaming read bandwidth
// =============================================================================

__global__ void k_bandwidth(const float4 *__restrict__ a, size_t n4, float *sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0, 0, 0, 0);
    for (; i < n4; i += stride) {
        float4 v = a[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    if (s == 1234.5678f) sink[threadIdx.x & 255] = s;
}

typedef struct { double achieved_gbs, peak_gbs, util; const char *verdict; } BwResult;
static BwResult g_bw;

static void section_bandwidth(Topo *T, BwResult *B) {
    banner("SECTION 5 — ACHIEVED STREAMING READ BANDWIDTH");

    memset(B, 0, sizeof(*B));
    size_t bytes = T->bw_array_bytes & ~(size_t)63;
    size_t n4 = bytes / sizeof(float4);
    int blocks = T->sm_count * 4;        // scales with the part, not hardcoded
    int threads = 256;
    int reps = g_quick ? 5 : 20;

    printf("  array   : %.1f MB (4 x L2 — guarantees every access misses L2)\n",
           bytes / 1048576.0);
    printf("  launch  : %d blocks x %d threads (SM_count x 4, derived)\n", blocks, threads);
    printf("  reps    : %d\n\n", reps);

    float4 *d_a = NULL; float *d_sink = NULL;
    if (cudaMalloc(&d_a, bytes) != cudaSuccess) {
        printf("  [skip] allocation of %.1f MB failed\n", bytes / 1048576.0);
        cudaGetLastError(); B->verdict = "SKIPPED"; return;
    }
    CK(cudaMalloc(&d_sink, 256 * sizeof(float)));
    CK(cudaMemset(d_a, 0, bytes));

    k_bandwidth<<<blocks, threads>>>(d_a, n4, d_sink);   // warm
    CK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int r = 0; r < reps; r++) k_bandwidth<<<blocks, threads>>>(d_a, n4, d_sink);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));

    B->achieved_gbs = (double)reps * bytes / (ms * 1e-3) / 1e9;
    if (T->prop.memoryClockRate > 0 && T->prop.memoryBusWidth > 0)
        B->peak_gbs = 2.0 * T->prop.memoryClockRate * 1e3
                    * (T->prop.memoryBusWidth / 8.0) / 1e9;

    printf("  achieved : %.0f GB/s\n", B->achieved_gbs);
    if (B->peak_gbs > 0) {
        B->util = B->achieved_gbs / B->peak_gbs;
        printf("  peak     : %.0f GB/s  -> utilisation %.1f%%\n",
               B->peak_gbs, B->util * 100.0);
    } else {
        printf("  peak     : runtime reports no usable memory clock; utilisation omitted\n");
    }

    sub("mental-model check");
    if (B->peak_gbs <= 0) {
        B->verdict = "NO REFERENCE";
        printf("    Cannot classify without a peak figure. Record the absolute number\n");
        printf("    and compare against the part's published bandwidth by hand.\n");
    } else if (B->util > 0.95) {
        B->verdict = "IMPLAUSIBLE";
        printf("    >95%% of theoretical peak is not achievable by a read-only streaming\n");
        printf("    kernel. Most likely the array is partly L2-resident (array too small\n");
        printf("    relative to L2) or the compiler hoisted the loads. Treat as invalid.\n");
    } else if (B->util > 0.70) {
        B->verdict = "HEALTHY";
        printf("    In the band a well-formed streaming read should reach. The memory\n");
        printf("    path is not the thing limiting anything else in this run.\n");
    } else if (B->util > 0.40) {
        B->verdict = "MODERATE";
        printf("    Below what this part should reach but not pathological. Possible\n");
        printf("    causes: insufficient blocks to saturate, ECC overhead, or a shared\n");
        printf("    GPU. If this node is shared, every delta in Section 10 is suspect.\n");
    } else {
        B->verdict = "LOW — SHARED OR THROTTLED";
        printf("    Well below what the part should deliver. Before trusting anything\n");
        printf("    downstream, confirm exclusive access to this GPU (nvidia-smi) and\n");
        printf("    confirm the part is not power- or thermally capped.\n");
    }

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaFree(d_a)); CK(cudaFree(d_sink));
}

// =============================================================================
// §6  OCCUPANCY  — empirical resident-warp ceiling per SM
// =============================================================================
//
// CORRECTION TO AN EARLIER PLAN
//   A previous version of this plan proposed launching <<<1, 2048>>> to fill 64
//   warp slots on a Hopper SM. That launch is INVALID: maxThreadsPerBlock is
//   1024 on every current NVIDIA part, so 2048 threads in one block fails at
//   launch. The ceiling is a per-SM property reached by multiple co-resident
//   blocks, not by one large block.
//   Method used instead: flood the device, have each warp register its arrival
//   on its own SM with an atomic counter, track the running maximum, and have
//   warps hold station long enough that residency genuinely overlaps.
// =============================================================================

__global__ void k_warp_census(int *cur, int *mx, int iters, float *sink) {
    uint32_t sm = dev_smid();
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        int c = atomicAdd(&cur[sm], 1) + 1;
        atomicMax(&mx[sm], c);
    }
    float a = 0.001f * (float)(threadIdx.x + 1);
    for (int i = 0; i < iters; i++) a = __fmaf_rn(a, 0.999999f, 0.000001f);
    if (a == 12345.678f) sink[0] = a;
    if (lane == 0) atomicSub(&cur[sm], 1);
}

typedef struct {
    int reported_slots, observed_max, sm_covered;
    double ratio; const char *verdict;
} OccResult;
static OccResult g_occ;

static void section_occupancy(Topo *T, OccResult *O) {
    banner("SECTION 6 — RESIDENT WARP CEILING (empirical, per SM)");

    memset(O, 0, sizeof(*O));
    O->reported_slots = T->warp_slots_per_sm;

    int nsm_slots = 512;   // indexable smid space, generous
    int *d_cur, *d_mx; float *d_sink;
    CK(cudaMalloc(&d_cur, nsm_slots * sizeof(int)));
    CK(cudaMalloc(&d_mx,  nsm_slots * sizeof(int)));
    CK(cudaMalloc(&d_sink, sizeof(float)));
    CK(cudaMemset(d_cur, 0, nsm_slots * sizeof(int)));
    CK(cudaMemset(d_mx,  0, nsm_slots * sizeof(int)));

    // Small blocks, no shared memory, minimal registers -> occupancy limited by
    // warp slots rather than by any other resource. That is exactly the ceiling
    // we want to measure.
    int threads = 128;                               // 4 warps per block
    int warps_per_block = threads / T->prop.warpSize;
    int blocks_needed = (T->warp_slots_per_sm / warps_per_block) * T->sm_count;
    int blocks = blocks_needed * 2;                  // oversubscribe 2x
    int iters = g_quick ? 200000 : 1000000;          // hold station

    printf("  launch  : %d blocks x %d threads (%d warps/block)\n",
           blocks, threads, warps_per_block);
    printf("  target  : %d warp slots/SM reported by runtime, %d SMs\n",
           T->warp_slots_per_sm, T->sm_count);
    printf("  method  : per-SM atomic arrival counter + running max, warps hold\n");
    printf("            station for %d FMA iterations so residency overlaps\n\n", iters);

    k_warp_census<<<blocks, threads>>>(d_cur, d_mx, iters, d_sink);
    CK(cudaDeviceSynchronize());

    int *h_mx = (int *)malloc(nsm_slots * sizeof(int));
    CK(cudaMemcpy(h_mx, d_mx, nsm_slots * sizeof(int), cudaMemcpyDeviceToHost));

    int observed = 0, covered = 0, sum = 0;
    for (int i = 0; i < nsm_slots; i++) {
        if (h_mx[i] > 0) { covered++; sum += h_mx[i]; }
        if (h_mx[i] > observed) observed = h_mx[i];
    }
    O->observed_max = observed;
    O->sm_covered = covered;
    O->ratio = O->reported_slots > 0 ? (double)observed / O->reported_slots : 0;

    printf("  SMs that reported at least one warp : %d (of %d)\n", covered, T->sm_count);
    printf("  mean peak warps across those SMs    : %.1f\n",
           covered ? (double)sum / covered : 0.0);
    printf("  maximum concurrent warps on any SM  : %d\n", observed);
    printf("  runtime-reported slots per SM       : %d\n", O->reported_slots);
    printf("  observed / reported                 : %.2f\n", O->ratio);

    sub("mental-model check");
    if (covered < T->sm_count) {
        printf("    [NOTE] only %d of %d SMs were reached. If this run is inside a MIG\n",
               covered, T->sm_count);
        printf("           instance or a green context, that is expected and correct —\n");
        printf("           but it means SM-count-derived grid sizes elsewhere in this\n");
        printf("           file are oversized for the partition actually available.\n");
    }
    if (O->ratio >= 0.95) {
        O->verdict = "CONFIRMED";
        printf("    Reported ceiling is achievable in practice. Class III aggressor\n");
        printf("    sizing can use the runtime figure directly.\n");
    } else if (O->ratio >= 0.70) {
        O->verdict = "PARTIAL";
        printf("    Reached %.0f%% of the reported ceiling. Atomic arrival/departure\n",
               O->ratio * 100.0);
        printf("    skew accounts for some of this; the rest is real. Size the Class III\n");
        printf("    aggressor from the OBSERVED figure, not the reported one, or it will\n");
        printf("    under-pressure the scheduler.\n");
    } else {
        O->verdict = "WELL BELOW REPORTED";
        printf("    Only %.0f%% of the reported ceiling was ever co-resident. Something\n",
               O->ratio * 100.0);
        printf("    other than warp slots is limiting occupancy — registers, block-per-SM\n");
        printf("    cap, or an external tenant on this GPU. Resolve before using warp\n");
        printf("    slot counts in any saturation argument.\n");
    }
    printf("\n    SEPARATE POINT, WORTH STATING: warp-slot saturation is probably not\n");
    printf("    the right model for Class III anyway. Published work shows substantial\n");
    printf("    co-execution slowdown at single-digit achieved occupancy, where slots\n");
    printf("    were nowhere near full and instruction issue rate was the binding\n");
    printf("    constraint. This section measures the slot ceiling because it is cheap\n");
    printf("    and because the number is needed for sizing — not because filling the\n");
    printf("    slots is the mechanism. The IPC measurement needs a profiler and is\n");
    printf("    deliberately not attempted here.\n");

    free(h_mx);
    CK(cudaFree(d_cur)); CK(cudaFree(d_mx)); CK(cudaFree(d_sink));
}

// =============================================================================
// §7  SMEM LADDER  — how much dynamic shared memory is actually usable
// =============================================================================
//
// WHY BOTH SET-ATTRIBUTE AND A REAL LAUNCH
//   cudaFuncSetAttribute succeeding means the driver accepted the opt-in. It
//   does not mean a launch at that size will succeed. Both are tested.
//   Also relevant: static and dynamic shared memory are ADDITIVE. A kernel with
//   a stray static __shared__ array plus a dynamic request can silently exceed
//   the per-SM budget and quietly stop co-residing, with no error raised.
//   Every co-execution kernel in this file is dynamic-only for that reason.
// =============================================================================

__global__ void k_smem_probe(int nbytes, float *sink) {
    extern __shared__ float s[];
    int n = nbytes / (int)sizeof(float);
    int i = threadIdx.x;
    if (i < n) s[i] = (float)i;
    __syncthreads();
    if (threadIdx.x == 0 && n > 0) sink[blockIdx.x] = s[0];
}

static void section_smem(Topo *T) {
    banner("SECTION 7 — DYNAMIC SHARED MEMORY LADDER");

    printf("  runtime reports: %.1f KB/SM, %.1f KB/block opt-in maximum\n\n",
           T->smem_per_sm / 1024.0, T->smem_optin_max / 1024.0);

    float *d_sink; CK(cudaMalloc(&d_sink, 64 * sizeof(float)));

    // Ladder derived from the reported opt-in max, not from a fixed list.
    double fr[] = {0.20, 0.40, 0.60, 0.80, 0.90, 1.00, 1.05};
    int nf = (int)(sizeof(fr) / sizeof(fr[0]));
    size_t best_ok = 0;

    printf("    request(KB)   setAttribute   launch     note\n");
    printf("    -----------   ------------   ------     ----\n");
    for (int i = 0; i < nf; i++) {
        size_t req = (size_t)(fr[i] * (double)T->smem_optin_max) & ~(size_t)255;
        if (req == 0) continue;
        cudaError_t a = cudaFuncSetAttribute(k_smem_probe,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)req);
        cudaGetLastError();
        const char *astr = (a == cudaSuccess) ? "ok" : "REJECTED";
        const char *lstr = "-";
        if (a == cudaSuccess) {
            k_smem_probe<<<1, 256, req>>>((int)req, d_sink);
            cudaError_t l = cudaDeviceSynchronize();
            cudaGetLastError();
            lstr = (l == cudaSuccess) ? "ok" : "FAILED";
            if (l == cudaSuccess && req > best_ok) best_ok = req;
        }
        printf("    %11.1f   %12s   %6s     %s\n", req / 1024.0, astr, lstr,
               fr[i] > 1.0 ? "deliberately over the reported max" : "");
    }

    sub("mental-model check");
    printf("    largest dynamic SMEM that both opted in and launched: %.1f KB\n",
           best_ok / 1024.0);
    double blocks_per_sm = best_ok ? (double)T->smem_per_sm / (double)best_ok : 0;
    printf("    at that size, SMEM alone permits %.2f blocks per SM\n", blocks_per_sm);
    printf("\n    THIS IS WHY IT MATTERS FOR CO-EXECUTION:\n");
    printf("    On a part with a small SMEM budget, requesting roughly half of it per\n");
    printf("    block is enough to force the scheduler to separate two blocks onto\n");
    printf("    different SMs — that was the only lever available on consumer silicon.\n");
    printf("    Here, %.1f KB/SM means that lever behaves differently: to constrain\n",
           T->smem_per_sm / 1024.0);
    printf("    blocks-per-SM to 2 you would need ~%.1f KB per block.\n",
           T->smem_per_sm / 2048.0);
    printf("    If SM-level partitioning is available (Section 9), use that instead —\n");
    printf("    it controls placement directly rather than by resource starvation.\n");

    CK(cudaFree(d_sink));
}

// =============================================================================
// §8  DISPATCH SURFACE  — D(g,s): launch cost as a function of SM occupancy
// =============================================================================
//
// WHY THIS EXISTS AT ALL
//   A delta measured as (loaded time - idle time) silently conflates two
//   different phenomena: memory-hierarchy interference, and the increase in
//   launch/dispatch cost that occurs when the SMs are already busy. If dispatch
//   cost rises with occupancy, part of every reported delta is launch overhead.
//   This section measures that surface so it can be subtracted. Without it, a
//   reviewer can reproduce the delta and attribute all of it to overhead.
//
// WHY EAGER LAUNCH AND NOT GRAPH REPLAY
//   Graph replay removes host-side launch cost from the measurement. That is
//   useful for suppressing host-scheduler noise, but it measures a path that
//   production serving stacks do not take for every kernel. The correction
//   table has to match what the real system pays. Eager is the right primitive
//   here; a graph-replay column is reported alongside purely as a noise floor.
//
// WHY THE OCCUPANCY KERNEL IS NOT AN EMPTY SPIN
//   An empty spin holds warp slots and issues nothing. Real co-runners issue
//   instructions and touch memory. A correction table calibrated against an
//   empty spin is calibrated against a machine state that never occurs.
// =============================================================================

__global__ void k_null(void) { }

__global__ void k_occupy(volatile int *stop, int max_iters, float *sink) {
    extern __shared__ float s[];
    float a = 0.001f * (float)(threadIdx.x + 1);
    s[threadIdx.x & 255] = a;
    __syncthreads();
    for (int i = 0; i < max_iters; i++) {
        a = __fmaf_rn(a, 0.999999f, 0.000001f);
        if ((i & 2047) == 0 && *stop) break;          // host-driven exit
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = a + s[0];
}

#define MAX_DPTS 10
typedef struct {
    int n;
    int    grid[MAX_DPTS];
    double p50[MAX_DPTS], p95[MAX_DPTS], p99[MAX_DPTS];
    double idle_p50, slope_pct;
    const char *verdict;
} Dispatch;
static Dispatch g_disp;

static void section_dispatch(Topo *T, Dispatch *D) {
    banner("SECTION 8 — DISPATCH COST SURFACE D(g,s)");

    memset(D, 0, sizeof(*D));
    int nsm = T->sm_count;
    int pts[MAX_DPTS] = {0, 1, nsm / 4, nsm / 2, nsm, (3 * nsm) / 2, 2 * nsm};
    int npts = 7;
    int samples = g_quick ? 200 : 600;

    // occupancy kernel config: modest dynamic SMEM + real FMA work
    size_t occ_smem = T->smem_optin_max / 4;
    if (occ_smem < 4096) occ_smem = 4096;
    occ_smem &= ~(size_t)255;
    CK(cudaFuncSetAttribute(k_occupy, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int)occ_smem));

    printf("  occupancy kernel : %.1f KB dynamic SMEM + FMA chain (not an empty spin)\n",
           occ_smem / 1024.0);
    printf("  probe            : eager null-kernel launch, %d samples per point\n", samples);
    printf("  sweep            : 0 .. %d blocks (0 .. 2x SM count, derived)\n\n", 2 * nsm);

    int *h_stop; CK(cudaHostAlloc((void **)&h_stop, sizeof(int), cudaHostAllocMapped));
    int *d_stop; CK(cudaHostGetDevicePointer((void **)&d_stop, h_stop, 0));
    float *d_sink; CK(cudaMalloc(&d_sink, (size_t)(2 * nsm + 8) * sizeof(float)));

    cudaStream_t s_occ, s_probe;
    CK(cudaStreamCreateWithFlags(&s_occ, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s_probe, cudaStreamNonBlocking));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    double *t = (double *)malloc((size_t)samples * sizeof(double));

    printf("    blocks   P50(us)   P95(us)   P99(us)   vs idle\n");
    printf("    ------   -------   -------   -------   -------\n");

    for (int p = 0; p < npts; p++) {
        int g = pts[p];
        *h_stop = 0;
        if (g > 0) {
            k_occupy<<<g, 256, occ_smem, s_occ>>>(d_stop, 1 << 30, d_sink);
            // let the occupancy kernel actually land before probing
            for (volatile long w = 0; w < 2000000; w++) { }
        }

        for (int i = 0; i < samples; i++) {
            CK(cudaEventRecord(e0, s_probe));
            k_null<<<1, 32, 0, s_probe>>>();
            CK(cudaEventRecord(e1, s_probe));
            CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            t[i] = (double)ms * 1000.0;
        }

        if (g > 0) { *h_stop = 1; CK(cudaStreamSynchronize(s_occ)); }

        qsort(t, (size_t)samples, sizeof(double), cmp_d);
        D->grid[D->n] = g;
        D->p50[D->n]  = t[samples / 2];
        D->p95[D->n]  = t[(int)(0.95 * (samples - 1))];
        D->p99[D->n]  = t[(int)(0.99 * (samples - 1))];
        if (D->n == 0) D->idle_p50 = D->p50[0];
        double rel = D->idle_p50 > 0 ? (D->p50[D->n] / D->idle_p50 - 1.0) * 100.0 : 0;
        printf("    %6d   %7.2f   %7.2f   %7.2f   %+6.1f%%\n",
               g, D->p50[D->n], D->p95[D->n], D->p99[D->n], rel);
        D->n++;
    }

    D->slope_pct = D->idle_p50 > 0
                 ? (D->p50[D->n - 1] / D->idle_p50 - 1.0) * 100.0 : 0;

    sub("mental-model check: does dispatch cost depend on occupancy?");
    printf("    idle P50 : %.2f us\n", D->idle_p50);
    printf("    at 2x SM count, P50 is %+.1f%% relative to idle\n", D->slope_pct);
    if (fabs(D->slope_pct) < 10.0) {
        D->verdict = "FLAT — correction unnecessary";
        printf("    FLAT. Dispatch cost is effectively independent of SM occupancy over\n");
        printf("    the swept range. The dispatch-confound objection does not apply to\n");
        printf("    deltas measured on this part; say so explicitly in the writeup and\n");
        printf("    include this table as the evidence.\n");
    } else if (D->slope_pct > 0) {
        D->verdict = "RISING — correction required";
        printf("    RISING. Dispatch cost grows with occupancy. Every co-execution delta\n");
        printf("    measured on this part contains a component of this growth. Subtract\n");
        printf("    D(g,s) from each delta before reporting, and publish the surface so\n");
        printf("    the correction is auditable.\n");
    } else {
        D->verdict = "FALLING — investigate";
        printf("    FALLING. Dispatch getting cheaper under load is not physical. The\n");
        printf("    likely explanation is clock behaviour: the idle point was measured\n");
        printf("    at a lower clock than the loaded points. Re-run with a longer warmup\n");
        printf("    before using this table for anything.\n");
    }
    printf("\n    tail spread at the busiest point: P99/P50 = %.1fx\n",
           D->p50[D->n - 1] > 0 ? D->p99[D->n - 1] / D->p50[D->n - 1] : 0);
    printf("    A large ratio here means host-side scheduling noise, not GPU behaviour.\n");
    printf("    On a shared or virtualised host this ratio has reached 20x+; on a clean\n");
    printf("    exclusive node it should be small. This is the cleanest single indicator\n");
    printf("    of whether the measurement environment is trustworthy.\n");

    free(t);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(s_occ)); CK(cudaStreamDestroy(s_probe));
    CK(cudaFreeHost(h_stop)); CK(cudaFree(d_sink));
}

// =============================================================================
// §9  GREEN CONTEXTS  — SM-partitioned stream pair, probed not assumed
// =============================================================================
//
// WHAT THIS BUYS AND WHAT IT DOES NOT
//   SM-level partitioning raises the probability that two kernels are resident
//   simultaneously on disjoint SM sets. It does NOT guarantee that they overlap
//   in time: the work distributor still fills eligible SMs greedily, and nothing
//   at the warp-dispatch level enforces a hard partition.
//   Therefore partitioning is a LAYER, not a substitute for the temporal overlap
//   gate in Section 10. Both are used. Anyone who drops the overlap gate because
//   partitioning is enabled is asserting concurrency they have not measured —
//   that exact substitution (SM-identity as a proxy for concurrency) is how a
//   previous run reported perfect co-location that was actually pure sequential
//   execution on a single SM.
// =============================================================================

typedef struct {
    int available;
    int sm_each;
    cudaStream_t sA, sB;
    const char *note;
} GreenPair;
static GreenPair g_green;

static void section_greenctx(Topo *T, GreenPair *G) {
    banner("SECTION 9 — SM PARTITIONING (green contexts), PROBED");

    memset(G, 0, sizeof(*G));
    G->available = 0;
    G->note = "not attempted";

#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    CUresult r;
    CUdevice dev;
    CUcontext pctx;

    r = cuInit(0);
    if (r != CUDA_SUCCESS) { G->note = "cuInit failed"; goto report; }
    r = cuDeviceGet(&dev, T->dev);
    if (r != CUDA_SUCCESS) { G->note = "cuDeviceGet failed"; goto report; }
    r = cuDevicePrimaryCtxRetain(&pctx, dev);
    if (r != CUDA_SUCCESS) { G->note = "primary ctx retain failed"; goto report; }
    cuCtxSetCurrent(pctx);

    {
        CUdevResource full, remaining;
        CUdevResource groups[2];
        unsigned nbGroups = 2;

        r = cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM);
        if (r != CUDA_SUCCESS) { G->note = "cuDeviceGetDevResource unsupported"; goto report; }

        unsigned min_per_group = (unsigned)(T->sm_count / 2);
        if (min_per_group < 1) min_per_group = 1;

        r = cuDevSmResourceSplitByCount(groups, &nbGroups, &full, &remaining,
                                        0, min_per_group);
        if (r != CUDA_SUCCESS || nbGroups < 2) {
            G->note = "SM split rejected by driver"; goto report;
        }

        CUdevResourceDesc dA, dB;
        CUgreenCtx gA, gB;
        CUstream s1, s2;

        if (cuDevResourceGenerateDesc(&dA, &groups[0], 1) != CUDA_SUCCESS ||
            cuDevResourceGenerateDesc(&dB, &groups[1], 1) != CUDA_SUCCESS) {
            G->note = "resource descriptor generation failed"; goto report;
        }
        if (cuGreenCtxCreate(&gA, dA, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
            cuGreenCtxCreate(&gB, dB, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            G->note = "green context creation failed"; goto report;
        }
        if (cuGreenCtxStreamCreate(&s1, gA, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS ||
            cuGreenCtxStreamCreate(&s2, gB, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
            G->note = "green context stream creation failed"; goto report;
        }

        G->sA = (cudaStream_t)s1;
        G->sB = (cudaStream_t)s2;
        G->sm_each = (int)min_per_group;
        G->available = 1;
        G->note = "green contexts active";
    }
#else
    G->note = "built against CUDA < 12.4 — green context API unavailable";
#endif

report:
    printf("  status : %s\n", G->note);
    if (G->available) {
        printf("  split  : 2 groups of >= %d SMs each (device has %d)\n",
               G->sm_each, T->sm_count);
        printf("  Section 10 will run BOTH modes: persistence (serialised) and\n");
        printf("  concurrent (partitioned). Comparing them is the point.\n");

        // probe: do blocks from the two contexts actually land on disjoint SMs?
        sub("placement probe");
        {
            int nsm_slots = 512;
            int *d_cur, *d_mx; float *d_sink;
            CK(cudaMalloc(&d_cur, nsm_slots * sizeof(int)));
            CK(cudaMalloc(&d_mx,  nsm_slots * sizeof(int)));
            CK(cudaMalloc(&d_sink, sizeof(float)));
            CK(cudaMemset(d_cur, 0, nsm_slots * sizeof(int)));
            CK(cudaMemset(d_mx,  0, nsm_slots * sizeof(int)));
            k_warp_census<<<G->sm_each, 128, 0, G->sA>>>(d_cur, d_mx, 200000, d_sink);
            CK(cudaStreamSynchronize(G->sA));
            int *hA = (int *)malloc(nsm_slots * sizeof(int));
            CK(cudaMemcpy(hA, d_mx, nsm_slots * sizeof(int), cudaMemcpyDeviceToHost));

            CK(cudaMemset(d_cur, 0, nsm_slots * sizeof(int)));
            CK(cudaMemset(d_mx,  0, nsm_slots * sizeof(int)));
            k_warp_census<<<G->sm_each, 128, 0, G->sB>>>(d_cur, d_mx, 200000, d_sink);
            CK(cudaStreamSynchronize(G->sB));
            int *hB = (int *)malloc(nsm_slots * sizeof(int));
            CK(cudaMemcpy(hB, d_mx, nsm_slots * sizeof(int), cudaMemcpyDeviceToHost));

            int onlyA = 0, onlyB = 0, both = 0;
            for (int i = 0; i < nsm_slots; i++) {
                if (hA[i] > 0 && hB[i] > 0) both++;
                else if (hA[i] > 0) onlyA++;
                else if (hB[i] > 0) onlyB++;
            }
            printf("    SMs used only by context A : %d\n", onlyA);
            printf("    SMs used only by context B : %d\n", onlyB);
            printf("    SMs used by both           : %d\n", both);
            if (both == 0 && onlyA > 0 && onlyB > 0)
                printf("    -> DISJOINT. Partitioning is doing what it claims.\n");
            else if (both > 0)
                printf("    -> OVERLAPPING SM SETS. The split is advisory, not exclusive.\n"
                       "       Co-execution is still possible but placement is not\n"
                       "       controlled. Do not describe it as deterministic.\n");
            else
                printf("    -> INCONCLUSIVE (one or both contexts reported no SMs).\n");

            free(hA); free(hB);
            CK(cudaFree(d_cur)); CK(cudaFree(d_mx)); CK(cudaFree(d_sink));
        }
    } else {
        printf("  Section 10 will run in PERSISTENCE mode only. That measures a real\n");
        printf("  and reportable quantity — how much a victim slows down when its lines\n");
        printf("  were just displaced — but it is NOT concurrent interference. Label it\n");
        printf("  correctly in any writeup; the distinction is the whole claim.\n");
    }
}

// =============================================================================
// §10  RHO_CONFIRM  — the delta measurement, both modes
// =============================================================================
//
// THE FOUR FACTS THIS SECTION EXISTS TO ESTABLISH
//   1. delta_above > 0   — the instrument responds when the stressor working set
//                          exceeds L2
//   2. delta_below ~ 0   — the instrument reads nothing when it should not.
//                          THIS IS THE IMPORTANT ONE. An instrument that fires
//                          when it should be silent is worse than one that never
//                          fires, because the failure is invisible in the result.
//   3. overlap measured  — concurrency is observed, not inferred from SM identity
//   4. the gap between persistence mode and concurrent mode, which is the first
//      number this project has that distinguishes "lines were cold at start" from
//      "lines are being evicted during execution"
//
// TIMER PLACEMENT
//   In persistence mode the start event goes AFTER the cross-stream wait, never
//   before. Before the wait, the elapsed interval includes the stressor's entire
//   wall time and the resulting "delta" can exceed any physically possible value.
//   That exact bug produced a 219% reading on a control condition that should
//   have read zero.
// =============================================================================

__global__ void k_victim(const uint32_t *__restrict__ chase, uint32_t n,
                         int passes, uint32_t *smid_out,
                         uint64_t *wall_enter, uint64_t *wall_exit,
                         uint64_t *t_out, uint32_t *sink, int slot) {
    if (threadIdx.x != 0) return;
    uint64_t t0, t1;
    asm volatile("bar.sync 0;");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    uint32_t idx = 0, acc = 0;
    for (int p = 0; p < passes; p++)
        for (uint32_t s = 0; s < n; s++)
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(idx) : "l"(chase + idx) : "memory");
    acc ^= idx;
    asm volatile("bar.sync 0;");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(sink), "r"(acc) : "memory");
    smid_out[slot]   = dev_smid();
    wall_enter[slot] = t0;
    wall_exit[slot]  = t1;
    t_out[slot]      = t1 - t0;
}

__global__ void k_stressor(const uint32_t *__restrict__ chase, uint32_t n,
                           int passes, uint32_t *smid_out,
                           uint64_t *wall_enter, uint64_t *wall_exit,
                           uint32_t *sink, int slot) {
    if (threadIdx.x != 0) return;
    uint64_t t0, t1;
    asm volatile("bar.sync 0;");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    uint32_t idx = 0, acc = 0;
    for (int p = 0; p < passes; p++)
        for (uint32_t s = 0; s < n; s++)
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(idx) : "l"(chase + idx) : "memory");
    acc ^= idx;
    asm volatile("bar.sync 0;");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(sink), "r"(acc) : "memory");
    if (smid_out)   smid_out[slot]   = dev_smid();
    if (wall_enter) wall_enter[slot] = t0;
    if (wall_exit)  wall_exit[slot]  = t1;
}

typedef struct {
    double solo_p50_us, coex_p50_us, delta_pct;
    double solo_cv, coex_cv;
    int    n_overlap, n_iter, n_smid_match;
    const char *mode;
    const char *conf;
} DeltaRun;

typedef struct {
    DeltaRun persist_above, persist_below;
    DeltaRun concur_above,  concur_below;
    int      have_persist, have_concur;
} Rho;
static Rho g_rho;

typedef struct {
    uint32_t *d_victim, *d_above, *d_below;
    uint32_t  n_victim, n_above, n_below;
    uint32_t *d_sink_v, *d_sink_s;
    uint32_t *d_smid_v, *d_smid_s;
    uint64_t *d_wev, *d_wxv, *d_wes, *d_wxs, *d_tv;
    uint32_t *d_flush; size_t flush_n;
    int n_iter;
} RhoCtx;

static void rho_flush(RhoCtx *C, Topo *T) {
    k_flush<<<T->sm_count * 4, 256>>>(C->d_flush, C->flush_n);
    CK(cudaDeviceSynchronize());
}

static DeltaRun run_delta(RhoCtx *C, Topo *T, GreenPair *G,
                          int concurrent, int above, int stressor_passes) {
    DeltaRun R; memset(&R, 0, sizeof(R));
    R.mode = concurrent ? "concurrent" : "persistence";
    R.n_iter = C->n_iter;

    uint32_t *stress = above ? C->d_above : C->d_below;
    uint32_t  sn     = above ? C->n_above : C->n_below;

    cudaStream_t sv, ss;
    int own = 0;
    if (concurrent && G->available) { sv = G->sA; ss = G->sB; }
    else {
        CK(cudaStreamCreateWithFlags(&sv, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
        own = 1;
    }

    cudaEvent_t e0, e1, e_s;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e_s));

    double *tsolo = (double *)malloc((size_t)C->n_iter * sizeof(double));
    double *tcoex = (double *)malloc((size_t)C->n_iter * sizeof(double));

    // ---------------- SOLO -------------------------------------------------
    // Warm baseline: the victim's lines are resident from the previous iteration.
    // That is the production state — a decode kernel's cache is warm between
    // steps. An artificially cold baseline (memset before each iteration)
    // measures a scenario that does not occur and inflates every delta.
    rho_flush(C, T);
    k_victim<<<1, 32, 0, sv>>>(C->d_victim, C->n_victim, 2, C->d_smid_v,
                               C->d_wev, C->d_wxv, C->d_tv, C->d_sink_v, 0);
    CK(cudaStreamSynchronize(sv));

    for (int i = 0; i < C->n_iter; i++) {
        CK(cudaEventRecord(e0, sv));
        k_victim<<<1, 32, 0, sv>>>(C->d_victim, C->n_victim, 1, C->d_smid_v,
                                   C->d_wev, C->d_wxv, C->d_tv, C->d_sink_v, i);
        CK(cudaEventRecord(e1, sv));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        tsolo[i] = (double)ms * 1000.0;
    }

    // ---------------- COEX -------------------------------------------------
    rho_flush(C, T);   // prevent the warm SOLO victim from contaminating COEX

    for (int i = 0; i < C->n_iter; i++) {
        if (!concurrent) {
            // persistence: stressor completes, THEN victim is timed.
            k_stressor<<<1, 32, 0, ss>>>(stress, sn, stressor_passes,
                                         C->d_smid_s, C->d_wes, C->d_wxs,
                                         C->d_sink_s, i);
            CK(cudaEventRecord(e_s, ss));
            CK(cudaStreamWaitEvent(sv, e_s, 0));
            CK(cudaEventRecord(e0, sv));          // AFTER the wait. Non-negotiable.
            k_victim<<<1, 32, 0, sv>>>(C->d_victim, C->n_victim, 1, C->d_smid_v,
                                       C->d_wev, C->d_wxv, C->d_tv, C->d_sink_v, i);
            CK(cudaEventRecord(e1, sv));
            CK(cudaEventSynchronize(e1));
        } else {
            // concurrent: both launched without cross-stream ordering. Whether
            // they actually overlap is decided afterwards by the wall-clock gate,
            // not asserted here.
            k_stressor<<<1, 32, 0, ss>>>(stress, sn, stressor_passes,
                                         C->d_smid_s, C->d_wes, C->d_wxs,
                                         C->d_sink_s, i);
            CK(cudaEventRecord(e0, sv));
            k_victim<<<1, 32, 0, sv>>>(C->d_victim, C->n_victim, 1, C->d_smid_v,
                                       C->d_wev, C->d_wxv, C->d_tv, C->d_sink_v, i);
            CK(cudaEventRecord(e1, sv));
            CK(cudaEventSynchronize(e1));
            CK(cudaStreamSynchronize(ss));
        }
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        tcoex[i] = (double)ms * 1000.0;
    }

    // ---------------- temporal overlap gate --------------------------------
    // True concurrency requires the intervals to intersect:
    //   victim_enter < stressor_exit  AND  stressor_enter < victim_exit
    // SM identity is NOT evidence of concurrency: two kernels can occupy the
    // same SM one after the other. Reporting SM-match as co-location produced a
    // confident 100% co-location figure on a run that was entirely sequential.
    {
        uint64_t *wev = (uint64_t *)malloc((size_t)C->n_iter * sizeof(uint64_t));
        uint64_t *wxv = (uint64_t *)malloc((size_t)C->n_iter * sizeof(uint64_t));
        uint64_t *wes = (uint64_t *)malloc((size_t)C->n_iter * sizeof(uint64_t));
        uint64_t *wxs = (uint64_t *)malloc((size_t)C->n_iter * sizeof(uint64_t));
        uint32_t *smv = (uint32_t *)malloc((size_t)C->n_iter * sizeof(uint32_t));
        uint32_t *sms = (uint32_t *)malloc((size_t)C->n_iter * sizeof(uint32_t));
        CK(cudaMemcpy(wev, C->d_wev, (size_t)C->n_iter * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wxv, C->d_wxv, (size_t)C->n_iter * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wes, C->d_wes, (size_t)C->n_iter * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(wxs, C->d_wxs, (size_t)C->n_iter * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(smv, C->d_smid_v, (size_t)C->n_iter * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sms, C->d_smid_s, (size_t)C->n_iter * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < C->n_iter; i++) {
            if (wev[i] < wxs[i] && wes[i] < wxv[i]) R.n_overlap++;
            if (smv[i] == sms[i]) R.n_smid_match++;
        }
        free(wev); free(wxv); free(wes); free(wxs); free(smv); free(sms);
    }

    Stat ss_solo = stats_of(tsolo, C->n_iter);
    Stat ss_coex = stats_of(tcoex, C->n_iter);
    R.solo_p50_us = ss_solo.p50; R.solo_cv = ss_solo.cv;
    R.coex_p50_us = ss_coex.p50; R.coex_cv = ss_coex.cv;
    R.delta_pct = ss_solo.p50 > 0
                ? (ss_coex.p50 - ss_solo.p50) / ss_solo.p50 * 100.0 : 0.0;
    double worst = ss_solo.cv > ss_coex.cv ? ss_solo.cv : ss_coex.cv;
    R.conf = confidence_of(worst);

    free(tsolo); free(tcoex);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(e_s));
    if (own) { CK(cudaStreamDestroy(sv)); CK(cudaStreamDestroy(ss)); }
    return R;
}

static void print_delta(const char *label, DeltaRun *R) {
    printf("    %-26s SOLO %8.2f us (CV %.3f) | COEX %8.2f us (CV %.3f)\n",
           label, R->solo_p50_us, R->solo_cv, R->coex_p50_us, R->coex_cv);
    printf("    %-26s delta %+7.2f%%   confidence %s   overlap %d/%d   smid-match %d/%d\n",
           "", R->delta_pct, R->conf, R->n_overlap, R->n_iter,
           R->n_smid_match, R->n_iter);
}

static void section_rho(Topo *T, GreenPair *G, Rho *R) {
    banner("SECTION 10 — DELTA MEASUREMENT (rho_confirm)");

    RhoCtx C; memset(&C, 0, sizeof(C));
    C.n_iter = g_quick ? 40 : 120;
    C.n_victim = (uint32_t)(T->ws_victim_bytes / sizeof(uint32_t));
    C.n_above  = (uint32_t)(T->ws_stressor_above_bytes / sizeof(uint32_t));
    C.n_below  = (uint32_t)(T->ws_stressor_below_bytes / sizeof(uint32_t));

    printf("  victim WS       : %.2f MB (0.25 x L2) — resident when undisturbed\n",
           T->ws_victim_bytes / 1048576.0);
    printf("  stressor ABOVE  : %.2f MB (2.00 x L2) — pigeonhole: full displacement\n",
           T->ws_stressor_above_bytes / 1048576.0);
    printf("  stressor BELOW  : %.2f MB (0.05 x L2) — cannot displace; control\n",
           T->ws_stressor_below_bytes / 1048576.0);
    printf("  iterations      : %d per condition\n\n", C.n_iter);

    // allocate
    {
        uint32_t *h;
        h = (uint32_t *)malloc(T->ws_victim_bytes);
        build_sattolo_cycle(h, C.n_victim, 7u);
        if (!verify_single_cycle(h, C.n_victim))
            printf("  [FATAL-LOGIC] victim cycle is not a single n-cycle.\n");
        CK(cudaMalloc(&C.d_victim, T->ws_victim_bytes));
        CK(cudaMemcpy(C.d_victim, h, T->ws_victim_bytes, cudaMemcpyHostToDevice));
        free(h);

        h = (uint32_t *)malloc(T->ws_stressor_above_bytes);
        build_sattolo_cycle(h, C.n_above, 11u);
        CK(cudaMalloc(&C.d_above, T->ws_stressor_above_bytes));
        CK(cudaMemcpy(C.d_above, h, T->ws_stressor_above_bytes, cudaMemcpyHostToDevice));
        free(h);

        h = (uint32_t *)malloc(T->ws_stressor_below_bytes);
        build_sattolo_cycle(h, C.n_below, 13u);
        CK(cudaMalloc(&C.d_below, T->ws_stressor_below_bytes));
        CK(cudaMemcpy(C.d_below, h, T->ws_stressor_below_bytes, cudaMemcpyHostToDevice));
        free(h);
    }
    CK(cudaMalloc(&C.d_sink_v, 4 * sizeof(uint32_t)));
    CK(cudaMalloc(&C.d_sink_s, 4 * sizeof(uint32_t)));
    CK(cudaMalloc(&C.d_smid_v, (size_t)C.n_iter * sizeof(uint32_t)));
    CK(cudaMalloc(&C.d_smid_s, (size_t)C.n_iter * sizeof(uint32_t)));
    CK(cudaMalloc(&C.d_wev, (size_t)C.n_iter * sizeof(uint64_t)));
    CK(cudaMalloc(&C.d_wxv, (size_t)C.n_iter * sizeof(uint64_t)));
    CK(cudaMalloc(&C.d_wes, (size_t)C.n_iter * sizeof(uint64_t)));
    CK(cudaMalloc(&C.d_wxs, (size_t)C.n_iter * sizeof(uint64_t)));
    CK(cudaMalloc(&C.d_tv,  (size_t)C.n_iter * sizeof(uint64_t)));
    C.flush_n = (2 * T->l2_bytes) / sizeof(uint32_t);
    CK(cudaMalloc(&C.d_flush, C.flush_n * sizeof(uint32_t)));

    // ---- stressor duration calibration (never hardcoded) --------------------
    sub("stressor duration calibration");
    int passes = 1;
    {
        // Measure one victim pass and one stressor pass, then choose the number
        // of stressor passes so the stressor outlives the victim by ~2x. A
        // hardcoded pass count calibrated on one part is wrong on every other
        // part and wrong on the same part at a different clock.
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        double vus = 0, sus = 0;
        for (int r = 0; r < 5; r++) {
            CK(cudaEventRecord(a));
            k_victim<<<1, 32>>>(C.d_victim, C.n_victim, 1, C.d_smid_v,
                                C.d_wev, C.d_wxv, C.d_tv, C.d_sink_v, 0);
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); vus += ms * 1000.0;
        }
        vus /= 5.0;
        for (int r = 0; r < 3; r++) {
            CK(cudaEventRecord(a));
            k_stressor<<<1, 32>>>(C.d_above, C.n_above, 1, C.d_smid_s,
                                  C.d_wes, C.d_wxs, C.d_sink_s, 0);
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); sus += ms * 1000.0;
        }
        sus /= 3.0;
        printf("    victim   1 pass : %9.2f us\n", vus);
        printf("    stressor 1 pass : %9.2f us\n", sus);
        if (sus > 0) {
            passes = (int)ceil(2.0 * vus / sus);
            if (passes < 1) passes = 1;
            if (passes > 64) passes = 64;
        }
        printf("    -> %d stressor pass(es) for >=2x victim duration (DERIVED)\n", passes);
        if (sus < 1.0)
            printf("    [ELIMINATION SUSPECTED] stressor pass under 1 us across %.2f MB.\n"
                   "       Check LDG count in SASS before believing any delta below.\n",
                   T->ws_stressor_above_bytes / 1048576.0);
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    }

    // ---- persistence mode (always available) --------------------------------
    sub("MODE A — persistence (stressor completes, then victim is timed)");
    printf("    measures: how much slower is a victim whose lines were just displaced\n");
    printf("    this is a real quantity, but it is NOT concurrent interference\n\n");
    R->persist_above = run_delta(&C, T, G, 0, 1, passes);
    print_delta("ABOVE threshold", &R->persist_above);
    R->persist_below = run_delta(&C, T, G, 0, 0, passes);
    print_delta("BELOW threshold", &R->persist_below);
    R->have_persist = 1;

    // ---- concurrent mode (only if partitioning worked) ----------------------
    if (G->available && T->prop.concurrentKernels) {
        sub("MODE B — concurrent (both launched unordered, overlap measured)");
        printf("    measures: how much slower is a victim while a stressor is running\n");
        printf("    this is the quantity the whole project is about\n\n");
        R->concur_above = run_delta(&C, T, G, 1, 1, passes);
        print_delta("ABOVE threshold", &R->concur_above);
        R->concur_below = run_delta(&C, T, G, 1, 0, passes);
        print_delta("BELOW threshold", &R->concur_below);
        R->have_concur = 1;
    } else {
        sub("MODE B — concurrent : SKIPPED");
        printf("    %s\n", G->available ? "device reports no concurrent kernel support"
                                        : "SM partitioning unavailable");
    }

    // ---- verdicts -----------------------------------------------------------
    sub("mental-model check");

    DeltaRun *A = R->have_concur ? &R->concur_above : &R->persist_above;
    DeltaRun *B = R->have_concur ? &R->concur_below : &R->persist_below;
    const char *which = R->have_concur ? "concurrent" : "persistence";

    printf("    primary mode for these verdicts: %s\n\n", which);

    // 1. false-positive control first. This is the gate that matters.
    printf("    [1] FALSE-POSITIVE CONTROL (below-threshold must read ~zero)\n");
    {
        double d = B->delta_pct;
        double noise = 100.0 * (B->solo_cv > B->coex_cv ? B->solo_cv : B->coex_cv);
        // B6: a noisy run must not widen the CLEAN band without limit. At CV=0.15
        // the raw noise is 15%, which would call a 14.9% control reading CLEAN.
        // Cap the band at 8%; floor it at 3% so a very quiet run is not held to
        // an impossibly tight standard.
        double effective_noise = noise;
        int noise_was_capped = 0;
        if (noise > 8.0) { effective_noise = 8.0; noise_was_capped = 1; }
        if (noise < 3.0) { effective_noise = 3.0; }
        printf("        delta_below = %+.2f%%, within-condition noise ~%.1f%%\n", d, noise);
        if (fabs(d) <= effective_noise) {
            printf("        CLEAN. The instrument is silent when it should be silent.\n");
            printf("        This is the single most important result in the file.\n");
        } else if (fabs(d) <= 3.0 * effective_noise) {
            printf("        MARGINAL. Below-threshold reading exceeds noise but not by\n");
            printf("        much. Likely causes, in order: insufficient flushing between\n");
            printf("        conditions, clock drift between SOLO and COEX blocks, or a\n");
            printf("        'below' working set that is not actually below the real\n");
            printf("        threshold. Check Section 3's first cliff position.\n");
            if (noise_was_capped)
                printf("        [NOTE] noise floor was capped from %.1f%% to 8%% — "
                       "the run has high CV; repeat on a quieter node\n", noise);
        } else {
            printf("        FAILED. The instrument fires when nothing should be happening.\n");
            printf("        Every above-threshold number in this run is untrustworthy.\n");
            printf("        Do not proceed to production kernel pairs. Debug this first.\n");
        }
    }

    // 2. signal presence
    printf("\n    [2] SIGNAL (above-threshold must respond)\n");
    {
        double d = A->delta_pct;
        double noise = 100.0 * (A->solo_cv > A->coex_cv ? A->solo_cv : A->coex_cv);
        printf("        delta_above = %+.2f%%, within-condition noise ~%.1f%%\n", d, noise);
        if (d > 3.0 * noise && d > 5.0)
            printf("        PRESENT and well clear of noise.\n");
        else if (d > noise) {
            printf("        PRESENT but close to noise. Usable as a direction, not as a\n");
            printf("        magnitude. More iterations or a cleaner node would help.\n");
        }
        else if (d > -noise)
            printf("        ABSENT. The stressor is not displacing the victim's lines.\n"
                   "        Either the working sets are mis-sized relative to the real\n"
                   "        cliff (compare Section 3), or the stressor loop is not\n"
                   "        executing. Check the calibration output above.\n");
        else
            printf("        NEGATIVE. The victim got faster under load, which is not\n"
                   "        physical for this mechanism. Suspect clock: the SOLO block\n"
                   "        probably ran at a lower clock than the COEX block.\n");
    }

    // 3. concurrency honesty
    printf("\n    [3] CONCURRENCY (was overlap observed, or only assumed?)\n");
    {
        printf("        temporal overlap : %d of %d iterations\n", A->n_overlap, A->n_iter);
        printf("        smid match       : %d of %d iterations\n", A->n_smid_match, A->n_iter);
        if (A->n_overlap == 0) {
            printf("        NO OVERLAP OBSERVED. Whatever this delta is, it is not\n");
            printf("        concurrent interference. Label it eviction persistence.\n");
            if (A->n_smid_match > 0) {
                printf("        NOTE: smid matched on %d iterations with zero overlap. That\n",
                       A->n_smid_match);
                printf("        is the exact trap: same SM, different times. If this run had\n");
                printf("        used smid-match as the co-location test it would have\n");
                printf("        reported co-execution that never happened.\n");
            }
        } else if (A->n_overlap < A->n_iter / 4) {
            printf("        SPARSE OVERLAP. Concurrency occurred but on a minority of\n");
            printf("        iterations. The pooled delta mixes two populations. Report\n");
            printf("        the gated subset separately before drawing conclusions.\n");
        } else {
            printf("        OVERLAP CONFIRMED on a substantial share of iterations. This\n");
            printf("        is measured concurrency, not inferred.\n");
        }
    }

    // 4. the comparison that is new
    if (R->have_concur && R->have_persist) {
        printf("\n    [4] PERSISTENCE vs CONCURRENT (the comparison this run adds)\n");
        double dp = R->persist_above.delta_pct, dc = R->concur_above.delta_pct;
        printf("        persistence delta : %+.2f%%\n", dp);
        printf("        concurrent  delta : %+.2f%%\n", dc);
        if (fabs(dp) < 1e-9) {
            printf("        persistence delta is ~zero; ratio undefined.\n");
        } else {
            double ratio = dc / dp;
            printf("        ratio             : %.2f\n", ratio);
            if (ratio > 1.15)
                printf("        CONCURRENT EXCEEDS PERSISTENCE. Continuous re-displacement\n"
                       "        during victim execution costs more than starting cold.\n"
                       "        This is the strongest form of the project's claim and it\n"
                       "        cannot be obtained from a serialised measurement at all.\n");
            else if (ratio > 0.85)
                printf("        COMPARABLE. Starting cold accounts for essentially all of\n"
                       "        the concurrent penalty. Serialised measurement is then an\n"
                       "        adequate proxy — which is useful to know, and makes the\n"
                       "        cheaper experiment defensible on hardware without\n"
                       "        partitioning support.\n");
            else
                printf("        CONCURRENT BELOW PERSISTENCE. Unexpected. Most likely the\n"
                       "        overlap window is short relative to victim duration, so the\n"
                       "        victim spends much of its life undisturbed. Check the\n"
                       "        overlap count and the derived stressor pass count.\n");
        }
    }

    CK(cudaFree(C.d_victim)); CK(cudaFree(C.d_above)); CK(cudaFree(C.d_below));
    CK(cudaFree(C.d_sink_v)); CK(cudaFree(C.d_sink_s));
    CK(cudaFree(C.d_smid_v)); CK(cudaFree(C.d_smid_s));
    CK(cudaFree(C.d_wev)); CK(cudaFree(C.d_wxv));
    CK(cudaFree(C.d_wes)); CK(cudaFree(C.d_wxs)); CK(cudaFree(C.d_tv));
    CK(cudaFree(C.d_flush));
}

// =============================================================================
// §11  MODEL  — first-order prediction, chosen by measured tier count
// =============================================================================
//
// THE POINT OF THIS SECTION IS NOT THE PREDICTION. It is the RATIO.
//   A prediction that matches says the first-order displacement model explains
//   the observation. A prediction that misses says there is a mechanism the
//   model does not contain, and the direction of the miss narrows down which.
//   Treat the ratio as a diagnostic instrument, not as a score.
//
//   Two-level form (one cliff):
//     delta_pred = miss_frac * (T_miss - T_hit) / T_hit
//   Three-level form (intermediate tier present):
//     delta_pred = f_mid * (T_mid - T_hit)/T_hit + f_miss * (T_miss - T_hit)/T_hit
//   The form is selected by what Section 3 and Section 4 actually found, not by
//   what the architecture is assumed to have.
// =============================================================================

static void section_model(Topo *T, Ladder *L, PartitionProbe *P, Rho *R) {
    banner("SECTION 11 — FIRST-ORDER MODEL AND RESIDUAL");

    if (L->n_tiers < 2) {
        printf("  Section 3 did not resolve at least two latency tiers. No prediction\n");
        printf("  can be formed. Fix the ladder before interpreting any delta.\n");
        return;
    }

    double T_hit  = L->tier_ns[0];
    double T_miss = L->tier_ns[L->n_tiers - 1];
    double T_mid  = (L->n_tiers >= 3) ? L->tier_ns[1] : 0.0;
    int three_level = (L->n_tiers >= 3) || P->bimodal;

    printf("  model form selected : %s\n", three_level ? "THREE-LEVEL" : "TWO-LEVEL");
    printf("    chosen because    : %s\n",
           (L->n_tiers >= 3) ? "Section 3 resolved an intermediate plateau"
         : P->bimodal        ? "Section 4 found a bimodal access distribution"
                             : "neither section found intermediate structure");
    printf("  T_hit  : %7.1f ns (~%.0f cyc)\n", T_hit, T_hit * g_clock.ghz_start);
    if (three_level && T_mid > 0)
        printf("  T_mid  : %7.1f ns (~%.0f cyc)\n", T_mid, T_mid * g_clock.ghz_start);
    printf("  T_miss : %7.1f ns (~%.0f cyc)\n", T_miss, T_miss * g_clock.ghz_start);

    // Above-threshold stressor is 2x L2, so a first-order displacement argument
    // says essentially all victim lines are gone. That is an upper bound, and
    // stating it as such is the honest framing.
    // B5: the intermediate-tier share comes from the measured partition split
    // (§4) when §4 found a bimodal distribution. Without it there is no basis
    // for a split, so fall back to 0.5 and say so.
    double f_miss = 1.0, f_mid = 0.0;
    if (three_level && T_mid > 0) {
        if (P->bimodal) {
            f_mid = P->hi_fraction;
        } else {
            f_mid = 0.5;
            printf("  [NOTE] §4 found no bimodal partition split; f_mid falls back to 0.5 "
                   "(unmeasured assumption)\n");
        }
        f_miss = 1.0 - f_mid;
    }

    double pred;
    if (three_level && T_mid > 0)
        pred = f_mid * (T_mid - T_hit) / T_hit + f_miss * (T_miss - T_hit) / T_hit;
    else
        pred = f_miss * (T_miss - T_hit) / T_hit;
    pred *= 100.0;

    DeltaRun *A = R->have_concur ? &R->concur_above : &R->persist_above;
    double meas = A->delta_pct;

    printf("\n  displacement fractions assumed : ");
    if (three_level && T_mid > 0) printf("f_mid %.2f, f_miss %.2f\n", f_mid, f_miss);
    else                          printf("f_miss %.2f\n", f_miss);
    printf("  predicted delta  : %+.1f%%\n", pred);
    printf("  measured delta   : %+.1f%%   (%s mode)\n", meas, A->mode);

    sub("mental-model check: what does the residual mean?");
    if (fabs(pred) < 1e-6) { printf("    prediction is zero; ratio undefined.\n"); return; }
    double ratio = meas / pred;
    printf("    ratio measured/predicted : %.2f\n\n", ratio);

    if (ratio > 0.70 && ratio < 1.40) {
        printf("    MODEL HOLDS. Displacement of victim lines, priced at the measured\n");
        printf("    latency gap, accounts for the observed slowdown. No additional\n");
        printf("    mechanism needs to be invoked at this working set.\n");
    } else if (ratio >= 1.40) {
        printf("    MEASURED EXCEEDS PREDICTION. Displacement alone does not account\n");
        printf("    for the slowdown; something is adding cost the latency ladder does\n");
        printf("    not capture. The usual suspect is queueing at the memory controller\n");
        printf("    under concurrent request pressure — a mechanism that is invisible to\n");
        printf("    a single-thread latency probe because it only appears when many\n");
        printf("    requests are in flight. If this ratio is persistently high, that is\n");
        printf("    an argument for a distinct interference class, not a calibration bug.\n");
        printf("    It would need a profiler to confirm; this file cannot settle it.\n");
    } else if (ratio > 0.20) {
        printf("    MEASURED BELOW PREDICTION. The assumed displacement fraction is too\n");
        printf("    aggressive, or the penalty paid is smaller than the full hit-to-miss\n");
        printf("    gap. On a part with an intermediate tier this is exactly what you\n");
        printf("    would expect: lines are being pushed to the intermediate level, not\n");
        printf("    all the way out, so the per-access penalty is the smaller gap.\n");
            if (!three_level) {
            printf("    NOTE: the two-level form was used here. If Section 3 or 4 is\n");
            printf("    borderline on intermediate structure, re-examine — a systematic\n");
            printf("    ratio below 1 is itself evidence for the three-level form.\n");
        }
    } else {
        printf("    MEASURED FAR BELOW PREDICTION. Either very little displacement is\n");
        printf("    actually occurring, or the victim was not cache-resident in the SOLO\n");
        printf("    baseline to begin with — in which case there was nothing to displace\n");
        printf("    and the experiment has no signal to detect. Check that the victim\n");
        printf("    working set sits below Section 3's first cliff.\n");
    }
    printf("\n    STANDING CAVEAT: the displacement fractions above are assumed, not\n");
    printf("    measured. Measuring them requires cache hit-rate counters under\n");
    printf("    co-execution, which a profiler can supply and this file cannot. Until\n");
    printf("    then the ratio is a direction-finder, not a validated model fit.\n");
}

// =============================================================================
// §12  EMIT  — machine-readable outputs + closing verdict table
// =============================================================================

static void section_emit(Topo *T, Ladder *L, PartitionProbe *P, BwResult *B,
                         OccResult *O, Dispatch *D, GreenPair *G, Rho *R) {
    banner("SECTION 12 — ARTIFACTS AND CLOSING VERDICT");

    // ---- l2_ladder.csv ------------------------------------------------------
    FILE *f = fopen("l2_ladder.csv", "w");
    if (f) {
        fprintf(f, "frac_of_l2,size_mb,ns_per_node,cycles_per_node,cv,tier\n");
        for (int p = 0; p < L->n_points; p++)
            if (L->ns_per_node[p] > 0)
                fprintf(f, "%.4f,%.4f,%.3f,%.1f,%.4f,%d\n", L->frac[p], L->mb[p],
                        L->ns_per_node[p], L->cyc_per_node[p], L->cv[p], L->tier[p]);
        fclose(f);
        printf("  wrote l2_ladder.csv\n");
    }

    // ---- dispatch_surface.csv ----------------------------------------------
    f = fopen("dispatch_surface.csv", "w");
    if (f) {
        fprintf(f, "blocks_occupied,p50_us,p95_us,p99_us\n");
        for (int i = 0; i < D->n; i++)
            fprintf(f, "%d,%.3f,%.3f,%.3f\n", D->grid[i], D->p50[i], D->p95[i], D->p99[i]);
        fclose(f);
        printf("  wrote dispatch_surface.csv\n");
    }

    // ---- calibration.json ---------------------------------------------------
    f = fopen("calibration.json", "w");
    if (f) {
        DeltaRun *A = R->have_concur ? &R->concur_above : &R->persist_above;
        DeltaRun *Bl= R->have_concur ? &R->concur_below : &R->persist_below;
        fprintf(f, "{\n");
        fprintf(f, "  \"device\": \"%s\",\n", T->prop.name);
        fprintf(f, "  \"arch\": \"sm_%d%d\",\n", T->prop.major, T->prop.minor);
        fprintf(f, "  \"sm_count\": %d,\n", T->sm_count);
        fprintf(f, "  \"warp_slots_per_sm_reported\": %d,\n", T->warp_slots_per_sm);
        fprintf(f, "  \"warp_slots_per_sm_observed\": %d,\n", O->observed_max);
        fprintf(f, "  \"l2_bytes\": %zu,\n", T->l2_bytes);
        fprintf(f, "  \"smem_per_sm_bytes\": %zu,\n", T->smem_per_sm);
        fprintf(f, "  \"smem_optin_max_bytes\": %zu,\n", T->smem_optin_max);
        fprintf(f, "  \"sm_clock_ghz_measured\": %.4f,\n", g_clock.ghz_start);
        fprintf(f, "  \"timer_overhead_ns\": %.2f,\n", g_clock.timer_overhead_ns);
        fprintf(f, "  \"l2_tier_count\": %d,\n", L->n_tiers);
        fprintf(f, "  \"l2_tier_ns\": [");
        for (int i = 0; i < L->n_tiers; i++)
            fprintf(f, "%s%.2f", i ? ", " : "", L->tier_ns[i]);
        fprintf(f, "],\n");
        fprintf(f, "  \"l2_cliff_fractions\": [");
        for (int i = 0; i < L->n_cliffs; i++)
            fprintf(f, "%s%.4f", i ? ", " : "", L->cliff_frac[i]);
        fprintf(f, "],\n");
        fprintf(f, "  \"ladder_shape\": \"%s\",\n",
                L->shape_verdict ? L->shape_verdict : "unknown");
        fprintf(f, "  \"access_distribution\": \"%s\",\n",
                P->verdict ? P->verdict : "unknown");
        fprintf(f, "  \"partition_bimodal\": %s,\n", P->bimodal ? "true" : "false");
        fprintf(f, "  \"partition_lo_ns\": %.2f,\n", P->lo_mean);
        fprintf(f, "  \"partition_hi_ns\": %.2f,\n", P->hi_mean);
        fprintf(f, "  \"achieved_bw_gbs\": %.1f,\n", B->achieved_gbs);
        fprintf(f, "  \"peak_bw_gbs\": %.1f,\n", B->peak_gbs);
        fprintf(f, "  \"dispatch_idle_p50_us\": %.3f,\n", D->idle_p50);
        fprintf(f, "  \"dispatch_slope_pct_at_2x_sm\": %.2f,\n", D->slope_pct);
        fprintf(f, "  \"dispatch_verdict\": \"%s\",\n", D->verdict ? D->verdict : "n/a");
        fprintf(f, "  \"sm_partitioning\": \"%s\",\n", G->note);
        fprintf(f, "  \"rho_method\": \"%s\",\n",
                G->available ? "sm_partitioned_streams+temporal_gate"
                             : "serialised+temporal_gate");
        fprintf(f, "  \"measurement_type\": \"%s\",\n",
                R->have_concur ? "concurrent_interference" : "eviction_persistence");
        fprintf(f, "  \"delta_above_pct\": %.3f,\n", A->delta_pct);
        fprintf(f, "  \"delta_below_pct\": %.3f,\n", Bl->delta_pct);
        fprintf(f, "  \"delta_confidence\": \"%s\",\n", A->conf);
        fprintf(f, "  \"n_overlap\": %d,\n", A->n_overlap);
        fprintf(f, "  \"n_iter\": %d,\n", A->n_iter);
        if (R->have_persist && R->have_concur) {
            fprintf(f, "  \"delta_above_persistence_pct\": %.3f,\n",
                    R->persist_above.delta_pct);
            fprintf(f, "  \"delta_above_concurrent_pct\": %.3f,\n",
                    R->concur_above.delta_pct);
        }
        fprintf(f, "  \"ws_victim_bytes\": %zu,\n", T->ws_victim_bytes);
        fprintf(f, "  \"ws_above_bytes\": %zu,\n", T->ws_stressor_above_bytes);
        fprintf(f, "  \"ws_below_bytes\": %zu\n", T->ws_stressor_below_bytes);
        fprintf(f, "}\n");
        fclose(f);
        printf("  wrote calibration.json\n");
    }

    // ---- closing table ------------------------------------------------------
    double ghz_end = measure_clock_ghz();
    double drift = g_clock.ghz_start > 0
                 ? (ghz_end / g_clock.ghz_start - 1.0) * 100.0 : 0;

    printf("\n  ---------------------------------------------------------------\n");
    printf("  CLOSING VERDICT TABLE\n");
    printf("  ---------------------------------------------------------------\n");
    printf("  clock drift start->end      : %+.1f%%  %s\n", drift,
           fabs(drift) < 3.0 ? "(stable)"
                             : "(UNSTABLE — cross-section comparisons are suspect)");
    printf("  L2 ladder shape             : %s\n", L->shape_verdict);
    printf("  access distribution         : %s\n", P->verdict ? P->verdict : "n/a");
    printf("  bandwidth                   : %s\n", B->verdict ? B->verdict : "n/a");
    printf("  warp ceiling                : %s (%d observed / %d reported)\n",
           O->verdict ? O->verdict : "n/a", O->observed_max, O->reported_slots);
    printf("  dispatch surface            : %s\n", D->verdict ? D->verdict : "n/a");
    printf("  SM partitioning             : %s\n", G->available ? "ACTIVE" : "UNAVAILABLE");
    printf("  measurement type achieved   : %s\n",
           R->have_concur ? "CONCURRENT INTERFERENCE" : "EVICTION PERSISTENCE");

    printf("\n  ---------------------------------------------------------------\n");
    printf("  WHAT THIS RUN LICENSES YOU TO CLAIM\n");
    printf("  ---------------------------------------------------------------\n");
    DeltaRun *A = R->have_concur ? &R->concur_above : &R->persist_above;
    DeltaRun *Bl= R->have_concur ? &R->concur_below : &R->persist_below;
    int clean_control = fabs(Bl->delta_pct) < 3.0;
    int real_signal   = A->delta_pct > 5.0;
    int real_overlap  = A->n_overlap > A->n_iter / 4;

    if (clean_control && real_signal && real_overlap)
        printf("  Control clean, signal present, overlap confirmed. The instrument is\n"
               "  measuring concurrent interference and reads zero when it should.\n"
               "  Production kernel pairs are the correct next step.\n");
    else if (clean_control && real_signal)
        printf("  Control clean and signal present, but overlap was not confirmed on\n"
               "  enough iterations. You may claim displacement interference. You may\n"
               "  NOT yet claim concurrent interference.\n");
    else if (clean_control)
        printf("  Control clean but no signal. The instrument is honest and currently\n"
               "  blind. Re-size the working sets against Section 3's measured cliff\n"
               "  rather than against an assumed L2 split, and re-run.\n");
    else
        printf("  Control not clean. Nothing else in this run can be relied upon.\n"
               "  Fix the below-threshold reading before interpreting any other number.\n");

    printf("\n  ---------------------------------------------------------------\n");
    printf("  WHAT THIS RUN DOES NOT ESTABLISH (state these as limitations)\n");
    printf("  ---------------------------------------------------------------\n");
    printf("  - Instruction-issue contention. Needs a profiler; not attempted here.\n");
    printf("  - Shared-memory-pressure interference as a separate class. Needs a\n");
    printf("    fourth aggressor and a residual test; not attempted here.\n");
    printf("  - Cache hit rates under co-execution. The displacement fractions in\n");
    printf("    Section 11 are assumed, which is why the ratio is a direction-finder\n");
    printf("    and not a model fit.\n");
    printf("  - SM-to-partition routing. Section 4 shows whether two latency modes\n");
    printf("    exist; it does not map SMs to partitions.\n");
    printf("  - Anything about production kernels. Every kernel here is synthetic.\n");

    printf("\n  Next, outside this binary:\n");
    printf("    cuobjdump --dump-sass h100_verify | grep -c LDG      # must be > 0\n");
    printf("    nvidia-smi --query-gpu=clocks.sm,clocks.mem,utilization.gpu,"
           "temperature.gpu --format=csv\n");
    printf("    ncu --set full --target-processes all ./h100_verify  # profiler pass\n");
}

// =============================================================================
// MAIN
// =============================================================================

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) g_quick = 1;
        else if (strcmp(argv[i], "--full") == 0) g_quick = 0;
        else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: %s [--quick|--full]\n", argv[0]); return 0;
        }
    }

    printf("================================================================\n");
    printf(" delta-bench unified hardware verification harness\n");
    printf(" mode: %s\n", g_quick ? "QUICK" : "FULL");
    printf(" nothing below is asserted; everything is measured and classified\n");
    printf("================================================================\n");

    section_topology(&g_topo);
    section_clock_and_warmup(&g_topo);
    section_l2_ladder(&g_topo, &g_ladder);
    section_partition(&g_topo, &g_part);
    section_bandwidth(&g_topo, &g_bw);
    section_occupancy(&g_topo, &g_occ);
    section_smem(&g_topo);
    section_dispatch(&g_topo, &g_disp);
    section_greenctx(&g_topo, &g_green);
    section_rho(&g_topo, &g_green, &g_rho);
    section_model(&g_topo, &g_ladder, &g_part, &g_rho);
    section_emit(&g_topo, &g_ladder, &g_part, &g_bw, &g_occ, &g_disp,
                 &g_green, &g_rho);

    printf("\n[done]\n");
    return 0;
}