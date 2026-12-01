/*
 * p_chase_definitive.cu — v4
 *
 * FIXES FROM v3:
 *   Fix 1: Per-sweep-point Hamiltonian cycle rebuild.
 *          v3 built one large cycle and used % n to constrain it.
 *          The cycle pointers for the first n elements point anywhere
 *          in 0..max_elems-1, so % n broke the successor chain.
 *          v4 builds and uploads a fresh n-element cycle per sweep point.
 *          The chain is exact. No modulo needed in chase_coarse.
 *
 *   Fix 2: Clock boost warmup before any measurement.
 *          WSL idles the SM clock to 210 MHz (10% of 2100 MHz max).
 *          At 210 MHz a 258-cycle reading is DRAM latency (1228 ns)
 *          not L2 latency (123 ns at 2100 MHz). The warmup loop runs
 *          the GPU hard for N_WARMUP_ITERS iterations before measuring
 *          to force clock boost. Clock is checked and printed before
 *          and after warmup so you can see if boost fired.
 *
 *   Fix 3: Tier thresholds corrected for cg-based sweep.
 *          ld.global.cg bypasses L1. The sweep never shows L1 latency.
 *          Tiers are: L2 (~150-300 cy at boosted clock) and DRAM (>350).
 *          The old thresholds (50 for L1, 250 for L2) were wrong for cg.
 *
 *   Fix 4: Cliff detection threshold corrected.
 *          Old: jump of 2x from prev_p50.
 *          New: jump of >150 cycles absolute AND new p50 > 350 cycles.
 *          More robust to noise at low working set sizes.
 *
 *   Fix 5: working_set_n parameter removed from chase_coarse.
 *          Per-point cycle rebuild makes it unnecessary. The cycle is
 *          exactly n elements so arr[j] always stays within bounds.
 *
 *   Fix 6: h_arr reused across sweep points (single malloc of max_elems,
 *          rebuilt in place per point). Avoids repeated malloc/free.
 *
 *   Fix 7: Clock state logged before and after warmup and after sweep.
 *          Uses %globaltimer inside a kernel to derive actual SM freq.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define CUDA_CHECK(call) do {                                           \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error %s:%d — %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(_e));            \
        exit(1);                                                        \
    }                                                                   \
} while(0)

/* ------------------------------------------------------------------ */
/* CONFIGURATION                                                        */
/* Change only these when porting to different hardware.               */
/* ------------------------------------------------------------------ */
#define CACHE_LINE_BYTES    128u
#define ELEM_BYTES          4u
#define ELEMS_PER_LINE      (CACHE_LINE_BYTES / ELEM_BYTES)  /* 32    */

/* Sweep: 16KB steps, stop at 3x L2 total                             */
#define SWEEP_STEP_LINES    128u   /* 16 KB per step                   */
#define CHAIN_LEN           32u    /* hops per timed measurement       */
#define N_RUNS              30u    /* runs per sweep point for median  */

/* Warmup: run GPU hard before measuring to force clock boost          */
/* 500 iterations of a large working set fill                          */
#define N_WARMUP_ITERS      500u

/* Tier thresholds for cg-based sweep (L1 never appears with cg)      */
/* These are cycle counts AT BOOSTED CLOCK (~2100 MHz on GA107)       */
/* L2 on GA107: ~150-280 cycles. DRAM: ~400-600 cycles.               */
#define THRESH_L2_LOW       100u   /* below this: something is wrong   */
#define THRESH_L2_HIGH      320u   /* above this: DRAM territory       */

/* ------------------------------------------------------------------ */
/* HOST: Hamiltonian-cycle successor array                              */
/*                                                                      */
/* arr[visit[i]] = visit[(i+1)%n]                                      */
/* Following arr[x] from any x visits every element exactly once       */
/* then returns to x. Single cycle. Fisher-Yates random visit order.  */
/* ------------------------------------------------------------------ */
static void build_successor_cycle(uint32_t* arr, uint32_t n, uint32_t seed)
{
    uint32_t* visit = (uint32_t*)malloc(n * sizeof(uint32_t));
    if (!visit) { fprintf(stderr, "OOM\n"); exit(1); }
    srand(seed);
    for (uint32_t i = 0; i < n; i++) visit[i] = i;
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(((uint64_t)(unsigned)rand() * (i+1)) >> 32);
        uint32_t t = visit[i]; visit[i] = visit[j]; visit[j] = t;
    }
    for (uint32_t i = 0; i < n; i++)
        arr[visit[i]] = visit[(i + 1) % n];
    free(visit);
}

static int verify_cycle(const uint32_t* arr, uint32_t n)
{
    uint8_t* seen = (uint8_t*)calloc(n, 1);
    if (!seen) { fprintf(stderr, "OOM verify\n"); exit(1); }
    uint32_t x = 0, count = 0;
    do {
        if (seen[x]) { free(seen); return 0; }
        seen[x] = 1; x = arr[x]; count++;
    } while (x != 0 && count <= n);
    int ok = (count == n && x == 0);
    free(seen);
    return ok;
}

/* ------------------------------------------------------------------ */
/* KERNEL: flush L2 via write-through stores                            */
/* st.global.wt bypasses L2 on the store, evicting existing lines.    */
/* ------------------------------------------------------------------ */
__global__ void flush_l2_kernel(uint32_t* __restrict__ buf, uint32_t n)
{
    uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t i = tid; i < n; i += stride)
        asm volatile("st.global.wt.u32 [%0], %1;"
                     :: "l"(buf+i), "r"(i) : "memory");
}

/* ------------------------------------------------------------------ */
/* KERNEL: clock overhead                                               */
/* Two back-to-back clock64 reads. Difference = timer cost.           */
/* Subtracted from every latency sample.                               */
/* ------------------------------------------------------------------ */
__global__ void measure_clock_overhead(uint64_t* result)
{
    if (threadIdx.x != 0) return;
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
    asm volatile("" ::: "memory");
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");
    result[0] = t1 - t0;
}

/* ------------------------------------------------------------------ */
/* KERNEL: derive actual SM frequency from dual timer                  */
/* globaltimer ticks at exactly 1 GHz regardless of SM clock.         */
/* clock64 ticks at the actual SM clock frequency.                     */
/* Their ratio gives the real SM frequency at measurement time.        */
/* This is how Build 1 derived actual_freq_ghz.                       */
/* ------------------------------------------------------------------ */
__global__ void measure_sm_freq(uint64_t* wall_out, uint64_t* cycle_out)
{
    if (threadIdx.x != 0) return;
    uint64_t wall_start, wall_end, cycle_start, cycle_end;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(wall_start) :: "memory");
    asm volatile("mov.u64 %0, %%clock64;"    : "=l"(cycle_start) :: "memory");

    /* Spin for ~1000 cycles to get a measurable interval              */
    for (volatile int i = 0; i < 1000; i++) {}

    asm volatile("mov.u64 %0, %%clock64;"    : "=l"(cycle_end) :: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(wall_end) :: "memory");

    wall_out[0]  = wall_end  - wall_start;
    cycle_out[0] = cycle_end - cycle_start;
}

/* ------------------------------------------------------------------ */
/* KERNEL: warmup — fills a large buffer to force clock boost          */
/* Runs N_WARMUP_ITERS times before any measurement.                  */
/* At idle, SM clock is 210 MHz (10% of max on GA107 laptop).         */
/* Sustained GPU load forces the boost governor to 2100 MHz.           */
/* ------------------------------------------------------------------ */
__global__ void warmup_kernel(
    const uint32_t* __restrict__ arr,
    uint32_t n_elems,
    uint32_t* sink)
{
    if (threadIdx.x != 0) return;
    uint32_t j = 0;
    for (uint32_t i = 0; i < n_elems; i++)
        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(j) : "l"(arr+j) : "memory");
    sink[0] = j;
}

/* ------------------------------------------------------------------ */
/* KERNEL: coarse p-chase — times CHAIN_LEN dependent loads            */
/*                                                                      */
/* Fix 5: working_set_n removed. The cycle is built for exactly n      */
/* elements so arr[j] is always valid. No modulo needed.               */
/*                                                                      */
/* Dependency barrier: asm volatile(""::"r"(j):"memory") forces t1    */
/* to postdate the final load (Jia et al. PTX pattern).               */
/*                                                                      */
/* cache_op: 0=cg (bypass L1, target L2)                              */
/*           1=cv (bypass all, coherence re-fetch)                    */
/*           2=ca (cache at all levels, for L1 measurement)           */
/* ------------------------------------------------------------------ */
__global__ void chase_coarse(
    const uint32_t* __restrict__ arr,
    uint32_t start,
    uint32_t chain_len,
    int      cache_op,
    uint64_t* result)
{
    if (threadIdx.x != 0) return;
    uint32_t j = start;
    uint64_t t0, t1;

    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");

    if (cache_op == 0) {
        for (uint32_t i = 0; i < chain_len; i++)
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
    } else if (cache_op == 1) {
        for (uint32_t i = 0; i < chain_len; i++)
            asm volatile("ld.global.cv.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
    } else {
        for (uint32_t i = 0; i < chain_len; i++)
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
    }

    asm volatile("" :: "r"(j) : "memory");
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");

    result[0] = t1 - t0;
    result[1] = (uint64_t)j;
}

/* ------------------------------------------------------------------ */
/* KERNEL: fine-grained p-chase — per-hop latency (Mei et al.)         */
/* Records latency and index for every hop.                            */
/* Used in Experiment C to see the full distribution.                  */
/* ------------------------------------------------------------------ */
__global__ void chase_fine(
    const uint32_t* __restrict__ arr,
    uint32_t start, uint32_t n_hops, int cache_op,
    uint32_t* latency_out, uint32_t* index_out)
{
    if (threadIdx.x != 0) return;
    uint32_t j = start;
    uint64_t t0, t1, overhead;

    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
    asm volatile("" ::: "memory");
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(overhead) :: "memory");
    overhead -= t0;

    for (uint32_t i = 0; i < n_hops; i++) {
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
        if (cache_op == 0)
            asm volatile("ld.global.cg.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
        else if (cache_op == 1)
            asm volatile("ld.global.cv.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
        else
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(j) : "l"(arr+j) : "memory");
        asm volatile("" :: "r"(j) : "memory");
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1) :: "memory");

        uint64_t raw = (t1 > t0) ? (t1 - t0) : 0ULL;
        latency_out[i] = (uint32_t)(raw > overhead ? raw - overhead : 0ULL);
        index_out[i]   = j;
    }
}

/* ------------------------------------------------------------------ */
/* KERNEL: fill — traverse n-element cycle once via cg                 */
/* Loads n elements into L2 (if they fit).                            */
/* After this kernel, the working set is warm in L2.                  */
/* ------------------------------------------------------------------ */
__global__ void chase_fill(
    const uint32_t* __restrict__ arr,
    uint32_t start, uint32_t n_elems, uint32_t* result_j)
{
    if (threadIdx.x != 0) return;
    uint32_t j = start;
    for (uint32_t i = 0; i < n_elems; i++)
        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(j) : "l"(arr+j) : "memory");
    result_j[0] = j;
}

/* ------------------------------------------------------------------ */
/* KERNEL: overflow — traverse separate overflow array                 */
/* ------------------------------------------------------------------ */
__global__ void chase_overflow(
    const uint32_t* __restrict__ overflow_arr,
    uint32_t start, uint32_t n_overflow, uint32_t* sink)
{
    if (threadIdx.x != 0) return;
    uint32_t j = start;
    for (uint32_t i = 0; i < n_overflow; i++)
        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(j) : "l"(overflow_arr+j) : "memory");
    sink[0] = j;
}

/* ------------------------------------------------------------------ */
/* KERNEL: MRU-protect element 0                                        */
/* Direct load to arr+0. NOT a chase step.                            */
/* chase_coarse(start=0, len=1) would load arr[0]'s SUCCESSOR.        */
/* We want to touch the cache line at address arr+0 itself.           */
/* ------------------------------------------------------------------ */
__global__ void mru_protect_elem0(
    const uint32_t* __restrict__ arr,
    uint32_t* sink)
{
    if (threadIdx.x != 0) return;
    uint32_t val;
    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(val) : "l"(arr + 0) : "memory");
    sink[0] = val;
}

/* ------------------------------------------------------------------ */
/* HOST: accessPolicyWindow helpers (sm_80+ only)                      */
/* ------------------------------------------------------------------ */
static void set_streaming_policy(cudaStream_t stream,
                                  void* ptr, size_t num_bytes)
{
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr  = ptr;
    attr.accessPolicyWindow.num_bytes = num_bytes;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyStreaming;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    CUDA_CHECK(cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr));
}

static void clear_streaming_policy(cudaStream_t stream)
{
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    CUDA_CHECK(cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr));
    CUDA_CHECK(cudaCtxResetPersistingL2Cache());
}

/* ------------------------------------------------------------------ */
/* HOST: flush L2                                                       */
/* ------------------------------------------------------------------ */
static uint32_t* g_flush_buf   = NULL;
static uint32_t  g_flush_elems = 0;

static void flush_l2(cudaStream_t stream, uint32_t l2_total_bytes)
{
    if (!g_flush_buf) {
        g_flush_elems = (l2_total_bytes + CACHE_LINE_BYTES) / ELEM_BYTES;
        CUDA_CHECK(cudaMalloc(&g_flush_buf,
                              g_flush_elems * sizeof(uint32_t)));
    }
    CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    int threads = 256;
    int blocks  = (g_flush_elems + threads - 1) / threads;
    flush_l2_kernel<<<blocks, threads, 0, stream>>>(
        g_flush_buf, g_flush_elems);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

/* ------------------------------------------------------------------ */
/* HOST: sort and statistics                                            */
/* ------------------------------------------------------------------ */
static int cmp_u64(const void* a, const void* b)
{
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

static uint64_t median_u64(uint64_t* arr, int n)
{
    qsort(arr, n, sizeof(uint64_t), cmp_u64);
    return arr[n / 2];
}

/* ------------------------------------------------------------------ */
/* HOST: measure and print actual SM frequency                          */
/* Uses globaltimer (1 GHz reference) vs clock64 (SM clock).          */
/* Prints MHz so you can see if boost fired.                           */
/* ------------------------------------------------------------------ */
static double measure_and_print_freq(cudaStream_t stream,
                                      const char* label)
{
    uint64_t *d_wall, *d_cycle;
    CUDA_CHECK(cudaMalloc(&d_wall,  sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_cycle, sizeof(uint64_t)));

    /* Run 10 times and take median to avoid single-sample jitter      */
    double freqs[10];
    for (int i = 0; i < 10; i++) {
        measure_sm_freq<<<1, 32, 0, stream>>>(d_wall, d_cycle);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        uint64_t wall, cycle;
        CUDA_CHECK(cudaMemcpy(&wall,  d_wall,  sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&cycle, d_cycle, sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
        freqs[i] = (wall > 0) ? (double)cycle / (double)wall : 0.0;
    }

    /* Sort and take median                                             */
    for (int i = 1; i < 10; i++) {
        double k = freqs[i]; int j = i - 1;
        while (j >= 0 && freqs[j] > k) { freqs[j+1] = freqs[j]; j--; }
        freqs[j+1] = k;
    }
    double freq_ghz = freqs[5];

    printf("%s SM clock: %.0f MHz", label, freq_ghz * 1000.0);
    if (freq_ghz < 1.0)
        printf(" *** THROTTLED — measurements will show inflated cycles\n");
    else if (freq_ghz < 1.5)
        printf(" *** BELOW BOOST — consider waiting for thermal recovery\n");
    else
        printf(" (boosted, OK)\n");

    cudaFree(d_wall);
    cudaFree(d_cycle);
    return freq_ghz;
}

/* ------------------------------------------------------------------ */
/* HOST: run clock boost warmup                                         */
/*                                                                      */
/* Fix 2: At WSL idle, SM clock drops to 210 MHz (10% of max).        */
/* Running the GPU hard for N_WARMUP_ITERS forces the boost governor   */
/* to raise the clock to ~2100 MHz on GA107.                          */
/*                                                                      */
/* Uses a large working set (full L2 × 3) to maximise memory           */
/* controller activity and guarantee the power governor responds.      */
/* ------------------------------------------------------------------ */
static void run_clock_boost_warmup(cudaStream_t stream,
                                    uint32_t l2_total_bytes)
{
    printf("Warmup: forcing clock boost...\n");

    double freq_before = measure_and_print_freq(stream, "  Before warmup:");

    /* Build a large array for warmup — does not need to be a cycle    */
    uint32_t warmup_elems = (3u * l2_total_bytes) / ELEM_BYTES;
    uint32_t* h_warmup = (uint32_t*)malloc(warmup_elems * sizeof(uint32_t));
    if (!h_warmup) { fprintf(stderr, "OOM warmup\n"); exit(1); }

    /* Simple sequential fill — we don't need random access for warmup */
    /* just need to keep the GPU busy with memory traffic              */
    build_successor_cycle(h_warmup, warmup_elems, 7);

    uint32_t* d_warmup;
    uint32_t* d_sink;
    CUDA_CHECK(cudaMalloc(&d_warmup, warmup_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sink,   sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_warmup, h_warmup,
                          warmup_elems * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    free(h_warmup);

    for (uint32_t i = 0; i < N_WARMUP_ITERS; i++) {
        warmup_kernel<<<1, 32, 0, stream>>>(d_warmup, warmup_elems, d_sink);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double freq_after = measure_and_print_freq(stream, "  After warmup: ");

    if (freq_after < 1.0) {
        printf("  WARNING: clock still throttled after warmup.\n");
        printf("  Possible causes:\n");
        printf("  1. Thermal throttling — GPU too hot. Check temperature.\n");
        printf("  2. Power limit — laptop power delivery constraint.\n");
        printf("  3. WSL driver not exposing boost clock to CUDA.\n");
        printf("  Measurements will show inflated cycle counts.\n");
        printf("  Consider running on native Linux for valid results.\n");
    } else if (freq_after < freq_before * 1.5) {
        printf("  Clock did not boost significantly. "
               "WSL may cap the clock.\n");
    } else {
        printf("  Clock boost successful (%.0f → %.0f MHz).\n",
               freq_before * 1000.0, freq_after * 1000.0);
    }

    cudaFree(d_warmup);
    cudaFree(d_sink);
    printf("\n");
}

/* ------------------------------------------------------------------ */
/* EXPERIMENT A: Working-set sweep to locate L2 cliff                  */
/*                                                                      */
/* Fix 1: Per-sweep-point cycle rebuild.                               */
/*   For each n, build a fresh n-element Hamiltonian cycle on the host */
/*   and upload it. chase_fill(n) warms exactly those n elements.      */
/*   chase_coarse(CHAIN_LEN) times exactly those elements.             */
/*   arr[j] is always valid because the cycle is bounded to n.         */
/*                                                                      */
/* Fix 3: Tier thresholds corrected for cg (L1 never appears).        */
/* Fix 4: Cliff detection uses absolute jump threshold.                */
/*                                                                      */
/* Returns cliff_cycles for use as l2_thresh in Experiment C.         */
/* ------------------------------------------------------------------ */
static uint64_t experiment_sweep(cudaStream_t stream,
                                  uint32_t l2_total_bytes,
                                  uint64_t clock_overhead)
{
    printf("=== EXPERIMENT A: Working-Set Sweep (L2 Cliff) ===\n");
    printf("Protocol: per-point cycle rebuild, warm(n) then time(32 hops)\n");
    printf("Note: ld.global.cg bypasses L1. Tiers are L2 and DRAM only.\n");
    printf("%-12s %-14s %-14s %-14s\n",
           "WS (KB)", "P50 (cycles)", "P95 (cycles)", "Tier");

    uint32_t max_elems  = (3u * l2_total_bytes) / ELEM_BYTES;
    uint32_t step_elems = SWEEP_STEP_LINES * ELEMS_PER_LINE;

    /* Fix 6: allocate host buffer once, rebuild in place per point    */
    uint32_t* h_arr = (uint32_t*)malloc(max_elems * sizeof(uint32_t));
    if (!h_arr) { fprintf(stderr, "OOM sweep\n"); exit(1); }

    /* Device buffer sized for max — reused per point                  */
    uint32_t* d_arr;
    CUDA_CHECK(cudaMalloc(&d_arr, max_elems * sizeof(uint32_t)));

    uint64_t* d_result;
    uint32_t* d_result_j;
    CUDA_CHECK(cudaMalloc(&d_result,   2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_result_j,     sizeof(uint32_t)));

    uint64_t samples[N_RUNS];
    uint64_t cliff_cycles = 350u;  /* default if not found             */
    uint64_t prev_p50     = 0u;
    int      cliff_found  = 0;

    for (uint32_t n = step_elems; n <= max_elems; n += step_elems) {
        uint32_t ws_bytes = n * ELEM_BYTES;

        /* Fix 1: build fresh n-element cycle for this sweep point     */
        build_successor_cycle(h_arr, n, 42);

        /* Skip verify for speed — only verify on first and last point */
        if (n == step_elems || n == max_elems) {
            if (!verify_cycle(h_arr, n)) {
                fprintf(stderr, "ABORT: cycle invalid at n=%u\n", n);
                exit(1);
            }
        }

        /* Upload exactly n elements — rest of d_arr is unused         */
        CUDA_CHECK(cudaMemcpy(d_arr, h_arr,
                              n * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));

        for (uint32_t r = 0; r < N_RUNS; r++) {
            /* Warm: load all n elements into L2 via cg               */
            /* If n > L2 capacity: self-evicts, time pass hits DRAM   */
            /* If n < L2 capacity: stays in L2, time pass hits L2     */
            chase_fill<<<1, 32, 0, stream>>>(
                d_arr, 0u, n, d_result_j);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            /* Time: 32 dependent hops through the same n-element cycle*/
            /* No modulo needed — cycle is exactly n elements         */
            chase_coarse<<<1, 32, 0, stream>>>(
                d_arr, 0u, CHAIN_LEN, 0 /* cg */, d_result);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            uint64_t raw;
            CUDA_CHECK(cudaMemcpy(&raw, d_result,
                                  sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost));
            uint64_t adj = raw > clock_overhead * CHAIN_LEN
                           ? raw - clock_overhead * CHAIN_LEN : 0ULL;
            samples[r] = adj / CHAIN_LEN;
        }

        uint64_t p50 = median_u64(samples, N_RUNS);

        /* Fix 5: safe p95 index                                       */
        uint32_t p95_idx = (uint32_t)(0.95f * (float)(N_RUNS - 1));
        if (p95_idx >= N_RUNS) p95_idx = N_RUNS - 1;
        uint64_t p95 = samples[p95_idx];

        /* Fix 3: tier thresholds for cg sweep                        */
        /* L1 never appears with cg. Tiers: L2 (~150-320cy) DRAM(>350)*/
        const char* tier;
        if      (p50 < THRESH_L2_LOW)  tier = "?? (clock throttled?)";
        else if (p50 < THRESH_L2_HIGH) tier = "L2";
        else if (p50 < 600)            tier = "DRAM";
        else                           tier = "DRAM+";

        printf("%-12u %-14llu %-14llu %s\n",
               ws_bytes / 1024,
               (unsigned long long)p50,
               (unsigned long long)p95,
               tier);

        /* Fix 4: cliff detection                                      */
        /* Require: absolute jump > 150 cycles AND new p50 > DRAM tier*/
        if (!cliff_found && prev_p50 > 0
            && p50 > prev_p50 + 150
            && p50 > THRESH_L2_HIGH) {
            cliff_cycles = (prev_p50 + p50) / 2;
            cliff_found  = 1;
            printf("  ^^^ L2→DRAM CLIFF at %u KB\n"
                   "      W_victim boundary: ~%llu cycles\n",
                   ws_bytes / 1024,
                   (unsigned long long)cliff_cycles);
        }
        prev_p50 = p50;
    }

    if (!cliff_found) {
        printf("\n  NOTE: cliff not detected in sweep.\n");
        printf("  If all points show DRAM: clock may still be throttled.\n");
        printf("  If all points show L2: step size may be too large.\n");
        printf("  Try reducing SWEEP_STEP_LINES to 32 and rerunning.\n");
        printf("  Using default cliff threshold: %llu cycles\n",
               (unsigned long long)cliff_cycles);
    }

    printf("  Cliff threshold passed to Experiment C: %llu cycles\n\n",
           (unsigned long long)cliff_cycles);

    free(h_arr);
    cudaFree(d_arr);
    cudaFree(d_result);
    cudaFree(d_result_j);

    return cliff_cycles;
}

/* ------------------------------------------------------------------ */
/* EXPERIMENT B: Cache operator semantics                               */
/*                                                                      */
/* Tests whether cg and cv are distinguished on this hardware.         */
/* Small WS (L2-resident after warm) should show:                     */
/*   cg: L2 latency (~150-280 cycles)                                 */
/*   cv: DRAM latency (~400+ cycles) IF cv bypasses                   */
/*   ca: same as cg (both cache at L2)                                */
/* If cg ≈ cv: operators not distinguished. Consumer silicon.          */
/* ------------------------------------------------------------------ */
static void experiment_operators(cudaStream_t stream,
                                  uint32_t l2_total_bytes,
                                  uint64_t clock_overhead)
{
    printf("=== EXPERIMENT B: Cache Operator Semantics ===\n");

    /* Small WS: 1/4 of L2 — comfortably fits in L2 after warm        */
    uint32_t small_n = (l2_total_bytes / 4) / ELEM_BYTES;
    /* Large WS: 3x L2 — guaranteed DRAM for all operators            */
    uint32_t large_n = (3u * l2_total_bytes) / ELEM_BYTES;

    uint32_t* h_small = (uint32_t*)malloc(small_n * sizeof(uint32_t));
    uint32_t* h_large = (uint32_t*)malloc(large_n * sizeof(uint32_t));
    if (!h_small || !h_large) { fprintf(stderr, "OOM\n"); exit(1); }

    build_successor_cycle(h_small, small_n, 42);
    build_successor_cycle(h_large, large_n, 43);

    if (!verify_cycle(h_small, small_n) ||
        !verify_cycle(h_large, large_n)) {
        fprintf(stderr, "ABORT: cycle invalid\n"); exit(1);
    }

    uint32_t *d_small, *d_large;
    CUDA_CHECK(cudaMalloc(&d_small, small_n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_large, large_n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_small, h_small,
                          small_n*sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_large, h_large,
                          large_n*sizeof(uint32_t), cudaMemcpyHostToDevice));
    free(h_small); free(h_large);

    uint64_t* d_result;
    uint32_t* d_result_j;
    CUDA_CHECK(cudaMalloc(&d_result,   2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_result_j,     sizeof(uint32_t)));

    uint64_t samples[N_RUNS];
    uint64_t results[6];

    const char* labels[] = {
        "cg small WS  (expect L2 ~150-280cy)",
        "cv small WS  (expect DRAM ~400cy if bypasses)",
        "ca small warm (expect L1 if < L1 size, else L2)",
        "cg large WS  (expect DRAM ~400+cy)",
        "cv large WS  (expect DRAM ~400+cy)",
        "ca large WS  (expect DRAM ~400+cy)"
    };

    for (int test = 0; test < 6; test++) {
        int      op       = test % 3;
        int      is_large = (test >= 3);
        uint32_t* d_arr   = is_large ? d_large : d_small;
        uint32_t  n_elem  = is_large ? large_n : small_n;

        for (uint32_t r = 0; r < N_RUNS; r++) {
            if (test == 2) {
                /* ca warm: do NOT flush. Warm with fill then time ca. */
                /* After fill the small WS is in L2.                  */
                /* ca then loads through L1 — if WS < L1 → L1 latency */
                chase_fill<<<1, 32, 0, stream>>>(
                    d_arr, 0u, n_elem, d_result_j);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                /* All other tests: flush, then warm into L2 for small */
                flush_l2(stream, l2_total_bytes);
                if (!is_large) {
                    chase_fill<<<1, 32, 0, stream>>>(
                        d_arr, 0u, n_elem, d_result_j);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }

            chase_coarse<<<1, 32, 0, stream>>>(
                d_arr, 0u, CHAIN_LEN, op, d_result);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            uint64_t raw;
            CUDA_CHECK(cudaMemcpy(&raw, d_result,
                                  sizeof(uint64_t), cudaMemcpyDeviceToHost));
            uint64_t adj = raw > clock_overhead * CHAIN_LEN
                           ? raw - clock_overhead * CHAIN_LEN : 0ULL;
            samples[r] = adj / CHAIN_LEN;
        }

        results[test] = median_u64(samples, N_RUNS);
        printf("  %-42s : %6llu cy\n",
               labels[test], (unsigned long long)results[test]);
    }

    printf("\n  INTERPRETATION:\n");
    uint64_t cg_s = results[0], cv_s = results[1];
    uint64_t cg_l = results[3], cv_l = results[4];

    if (cg_s < THRESH_L2_HIGH && cv_s > THRESH_L2_HIGH + 100) {
        printf("  cg vs cv: DISTINGUISHED.\n");
        printf("  cg=%llu cy (L2), cv=%llu cy (DRAM).\n",
               (unsigned long long)cg_s, (unsigned long long)cv_s);
        printf("  Cache operator semantics HONORED on this hardware.\n");
    } else if (cg_s < THRESH_L2_HIGH && cv_s < THRESH_L2_HIGH + 50) {
        printf("  cg vs cv: NOT DISTINGUISHED.\n");
        printf("  Both return ~%llu cycles for L2-resident data.\n",
               (unsigned long long)cg_s);
        printf("  Consumer silicon treating cg and cv identically.\n");
        printf("  LRU fingerprint via operator comparison: INVALID.\n");
        printf("  Use Experiment A cliff as W_victim. Policy label: N/A.\n");
    } else {
        printf("  cg=%llu cy, cv=%llu cy — AMBIGUOUS.\n",
               (unsigned long long)cg_s, (unsigned long long)cv_s);
        printf("  Possible clock throttling or intermediate cache structure.\n");
    }

    if (cg_l > THRESH_L2_HIGH && cv_l > THRESH_L2_HIGH)
        printf("  Large WS: cg=%llu cv=%llu — both DRAM. Consistent.\n",
               (unsigned long long)cg_l, (unsigned long long)cv_l);
    else
        printf("  Large WS: unexpected low latency. Clock may be throttled.\n");

    printf("\n");

    cudaFree(d_small); cudaFree(d_large);
    cudaFree(d_result); cudaFree(d_result_j);
}

/* ------------------------------------------------------------------ */
/* EXPERIMENT C: LRU Fingerprint                                        */
/*                                                                      */
/* Fill one partition into L2, MRU-protect element 0, overflow by one */
/* partition+1 element, probe to see if element 0 survived.           */
/*                                                                      */
/* mru_protect_elem0: direct load to arr+0. Not a chase step.         */
/* d_mru_sink: allocated once outside the loop.                       */
/* l2_thresh: passed in from Experiment A cliff result.               */
/* ------------------------------------------------------------------ */
static void experiment_lru_fingerprint(cudaStream_t stream,
                                        uint32_t l2_total_bytes,
                                        uint64_t clock_overhead,
                                        int      n_partitions,
                                        uint64_t l2_thresh)
{
    printf("=== EXPERIMENT C: LRU Fingerprint (partitions=%d) ===\n",
           n_partitions);
    printf("L2 threshold from Experiment A: %llu cycles\n",
           (unsigned long long)l2_thresh);
 
    uint32_t part_bytes     = l2_total_bytes / (uint32_t)n_partitions;
    uint32_t part_elems     = part_bytes / ELEM_BYTES;
    uint32_t overflow_elems = part_elems + ELEMS_PER_LINE;

    printf("Partition: %u KB (%u elems)\n",
           part_bytes / 1024, part_elems);
    printf("Overflow:  %u elems (partition + 1 cache line)\n\n",
           overflow_elems);

    uint32_t* h_fill = (uint32_t*)malloc(part_elems    * sizeof(uint32_t));
    uint32_t* h_over = (uint32_t*)malloc(overflow_elems * sizeof(uint32_t));
    if (!h_fill || !h_over) { fprintf(stderr, "OOM\n"); exit(1); }

    build_successor_cycle(h_fill, part_elems,    42);
    build_successor_cycle(h_over, overflow_elems, 99);

    if (!verify_cycle(h_fill, part_elems) ||
        !verify_cycle(h_over, overflow_elems)) {
        fprintf(stderr, "ABORT: cycle invalid\n"); exit(1);
    }

    uint32_t *d_fill, *d_overflow;
    CUDA_CHECK(cudaMalloc(&d_fill,     part_elems    * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_overflow, overflow_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_fill, h_fill,
                          part_elems*sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_overflow, h_over,
                          overflow_elems*sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    free(h_fill); free(h_over);

    uint32_t probe_hops = part_elems < 1024u ? part_elems : 1024u;
    uint32_t *d_lat, *d_idx;
    CUDA_CHECK(cudaMalloc(&d_lat, probe_hops * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_idx, probe_hops * sizeof(uint32_t)));

    uint32_t* d_result_j;
    uint32_t* d_sink;
    uint32_t* d_mru_sink;  /* allocated once outside loop              */
    CUDA_CHECK(cudaMalloc(&d_result_j, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sink,     sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_mru_sink, sizeof(uint32_t)));

    uint32_t* h_lat = (uint32_t*)malloc(probe_hops * sizeof(uint32_t));
    uint32_t* h_idx = (uint32_t*)malloc(probe_hops * sizeof(uint32_t));
    if (!h_lat || !h_idx) { fprintf(stderr, "OOM\n"); exit(1); }

    uint64_t l2_hit_count  = 0;
    uint64_t dram_count    = 0;
    uint64_t mru_lat_total = 0;
    uint32_t mru_found_count = 0;

    for (uint32_t run = 0; run < N_RUNS; run++) {

        /* 1. Cold start — evict everything                            */
        flush_l2(stream, l2_total_bytes);

        /* 2. Fill: load entire partition into L2                      */
        chase_fill<<<1, 32, 0, stream>>>(
            d_fill, 0u, part_elems, d_result_j);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* 3. MRU-protect element 0                                    */
        /* Direct ld.global.cg to arr+0 — touches that cache line     */
        /* making it the most recently used in its set.               */
        mru_protect_elem0<<<1, 32, 0, stream>>>(d_fill, d_mru_sink);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* 4. Mark fill as streaming — hardware evicts during overflow */
        set_streaming_policy(stream, d_fill,
                             part_elems * sizeof(uint32_t));

        /* 5. Overflow: bring in overflow_elems > part_elems new lines */
        chase_overflow<<<1, 32, 0, stream>>>(
            d_overflow, 0u, overflow_elems, d_sink);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* 6. Clear streaming policy                                    */
        clear_streaming_policy(stream);

        /* 7. Fine-grained probe of fill array                         */
        /* Per-hop latency tells us which elements survived in L2      */
        chase_fine<<<1, 32, 0, stream>>>(
            d_fill, 0u, probe_hops, 0 /* cg */, d_lat, d_idx);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpy(h_lat, d_lat,
                              probe_hops*sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_idx, d_idx,
                              probe_hops*sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));

        for (uint32_t i = 0; i < probe_hops; i++) {
            if (h_lat[i] < (uint32_t)l2_thresh) l2_hit_count++;
            else                                  dram_count++;

            /* Track MRU element (index 0) latency specifically        */
            if (h_idx[i] == 0u) {
                mru_lat_total += h_lat[i];
                mru_found_count++;
            }
        }
    }

    double   l2_rate = (double)l2_hit_count / (N_RUNS * probe_hops);
    uint64_t mru_avg = (mru_found_count > 0)
                       ? mru_lat_total / mru_found_count : 0ULL;

    printf("  L2 hit rate:            %.1f%%\n", l2_rate * 100.0);
    printf("  DRAM miss rate:         %.1f%%\n",
           (double)dram_count / (N_RUNS * probe_hops) * 100.0);
    printf("  MRU elem (idx=0) avg:   %llu cycles\n",
           (unsigned long long)mru_avg);
    printf("  MRU elem found in:      %u / %u probe sequences\n",
           mru_found_count, N_RUNS);

    printf("\n  RESULT:\n");
    if (mru_avg < l2_thresh)
        printf("  MRU element SURVIVED overflow. Consistent with LRU.\n");
    else if (mru_avg > 0)
        printf("  MRU element EVICTED. PLRU, FIFO, or set-congruence.\n");
    else
        printf("  MRU element not found in probe — chain did not reach idx=0.\n");

    if (l2_rate > 0.3)
        printf("  >30%% survived — overflow too small or set-congruence.\n"
               "  Try increasing overflow to 3x partition.\n");
    else if (l2_rate < 0.05)
        printf("  Nearly all evicted — overflow was effective.\n");

    printf("  JSON: {\"partitions\":%d,\"l2_rate\":%.3f,"
           "\"mru_lat\":%llu,\"thresh\":%llu}\n\n",
           n_partitions, l2_rate,
           (unsigned long long)mru_avg,
           (unsigned long long)l2_thresh);
    

    cudaFree(d_fill); cudaFree(d_overflow);
    cudaFree(d_lat);  cudaFree(d_idx);
    cudaFree(d_result_j); cudaFree(d_sink); cudaFree(d_mru_sink);
    free(h_lat); free(h_idx);
} 

/* ------------------------------------------------------------------ */
/* MAIN                                                                 */
/* ------------------------------------------------------------------ */
int main(void)
{
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));

    printf("=== P-CHASE DEFINITIVE v4 ===\n");
    printf("Device:       %s\n", props.name);
    printf("Architecture: sm_%d%d\n", props.major, props.minor);
    printf("SM count:     %d\n", props.multiProcessorCount);
    printf("L2 cache:     %.2f MB\n", props.l2CacheSize / 1048576.0f);
    printf("SMEM+L1/SM:   %zu KB (split: default ~100KB SMEM + 28KB L1)\n",
           props.sharedMemPerMultiprocessor / 1024);
    printf("accessPolicy: %s\n",
           props.major >= 8 ? "SUPPORTED (sm_80+)" : "NOT SUPPORTED");
    printf("\nAssumptions being made:\n");
    printf("  L2 = %.2f MB from cudaGetDeviceProperties\n",
           props.l2CacheSize / 1048576.0f);
    printf("  ld.global.cg bypasses L1 — L1 tier will NOT appear in sweep\n");
    printf("  Hamiltonian cycle defeats prefetcher (dependent chain)\n");
    printf("  SM clock must be boosted — warmup runs before measuring\n\n");

    uint32_t l2_bytes = (uint32_t)props.l2CacheSize;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Initial flush                                                    */
    flush_l2(stream, l2_bytes);

    /* Fix 2: force clock boost before any measurement                 */
    run_clock_boost_warmup(stream, l2_bytes);

    /* Clock overhead — median of 100 samples at boosted clock         */
    uint64_t* d_clk;
    CUDA_CHECK(cudaMalloc(&d_clk, sizeof(uint64_t)));
    uint64_t clk_samples[100];
    for (int i = 0; i < 100; i++) {
        measure_clock_overhead<<<1, 32, 0, stream>>>(d_clk);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&clk_samples[i], d_clk,
                              sizeof(uint64_t), cudaMemcpyDeviceToHost));
    }
    qsort(clk_samples, 100, sizeof(uint64_t), cmp_u64);
    uint64_t clock_overhead = clk_samples[50];
    printf("Clock overhead: %llu cycles\n\n",
           (unsigned long long)clock_overhead);
    cudaFree(d_clk);

    /* Check clock is boosted before trusting measurements             */
    double freq = measure_and_print_freq(stream, "Pre-measurement clock:");
    printf("\n");
    if (freq < 1.0) {
        printf("WARNING: SM clock below 1 GHz. Results will be unreliable.\n");
        printf("On WSL this may be a driver limitation.\n");
        printf("Consider: run on native Linux, or accept that cycle counts\n");
        printf("are inflated but the cliff LOCATION (in KB) is still valid.\n\n");
    }

    /* Run experiments                                                  */
    uint64_t cliff = experiment_sweep(stream, l2_bytes, clock_overhead);

    experiment_operators(stream, l2_bytes, clock_overhead);

    /* Try both 2 and 3 partitions — whichever gives cleaner signal   */
    experiment_lru_fingerprint(stream, l2_bytes, clock_overhead, 2, cliff);
    experiment_lru_fingerprint(stream, l2_bytes, clock_overhead, 3, cliff);

    /* Final clock check                                                */
    printf("Post-measurement clock: ");
    measure_and_print_freq(stream, "");
    printf("\n");

    printf("=== SUMMARY ===\n");
    printf("Exp A: cliff at ~%llu cycles = W_victim KB boundary.\n",
           (unsigned long long)cliff);
    printf("       The KB value where latency jumps is W_victim.\n");
    printf("       This feeds calibration/l2_cliff.json.\n\n");
    printf("Exp B: if cg ≈ cv for small WS: operators not distinguished.\n");
    printf("       This is a hardware limitation of consumer silicon.\n");
    printf("       The cliff location from Exp A is still valid.\n\n");
    printf("Exp C: MRU survived → LRU. Evicted → PLRU/FIFO.\n");
    printf("       >30%% survived → overflow too small, retry.\n");

    if (g_flush_buf) cudaFree(g_flush_buf);
    cudaStreamDestroy(stream);
    return 0;
}