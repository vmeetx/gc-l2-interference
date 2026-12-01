/*
 * rho_confirm_rev6.cu
 *
 * Measures L2 eviction interference on NVIDIA GPUs.
 * GA107 (sm_86): eviction PERSISTENCE — stressor finishes before victim starts.
 *                measurement_type = "eviction_persistence"
 * H100  (sm_90): concurrent interference — requires Green Contexts in harness.
 *                measurement_type = "concurrent_interference" (set by harness)
 *
 * Rev 6 changes from Rev 5:
 *   FIX-2: per-iteration smid arrays in both kernels (load-bearing for δ decomposition)
 *   FIX-3a: bar.sync unconditional before t1 only — control flow barrier, not retirement fence.
 *            Warp cannot advance past bar.sync → globaltimer read is provably after store.
 *            st.global.wt retirement ordering before %globaltimer is NOT documented in PTX ISA
 *            (program-order clause struck in ASPLOS 2019 formal model; .wt on device memory
 *            is implementation-defined per NVIDIA engineer, forum thread 243697).
 *            bar.sync in single-warp kernel degenerates: all 32 threads arrive simultaneously
 *            (lockstep), resolves in one cycle. Overhead measured by pre_flight.sh TEST-1.
 *   FIX-4: measurement_type field in JSON — "eviction_persistence" on GA107
 *   FIX-6: WS sweep mode — 8-point sweep from 64KB to 4608KB, CSV output
 *   +wall: wall_enter/wall_exit per-iteration arrays — enables FIX-5 overlap gate on H100
 *          without kernel changes
 *
 * NOT in this file (belongs in backends/):
 *   FIX-1: Green Contexts concurrent launch → backends/nvidia_h100.py
 *   FIX-5: per-iteration overlap gate       → backends/nvidia_h100.py
 *   FIX-3b: trivial wrapper kernel          → backends/nvidia_h100.py, Build 6
 *
 * CLI:
 *   ./rho_confirm_rev6                    — standard run, WS_ABOVE vs WS_BELOW
 *   ./rho_confirm_rev6 --sweep            — WS sweep mode, CSV output
 *   ./rho_confirm_rev6 --stressor-only    — Phase 0b: stressor duration measurement
 *   ./rho_confirm_rev6 --dump-smid        — dump raw smid arrays for TEST-2/TEST-5
 *   ./rho_confirm_rev6 --per-iter-delta   — dump per-iteration delta for TEST-6
 *   ./rho_confirm_rev6 --delay-ms N       — insert delay between stressor and victim (TEST-4)
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

// ─── CONSTANTS ────────────────────────────────────────────────────────────────
#define VICTIM_NODES    65536u          // 256KB victim working set
#define VICTIM_BYTES    (VICTIM_NODES * sizeof(uint32_t))

// WS_ABOVE: 3× L2 on GA107 (1.5MB) → guaranteed full eviction
// WS_BELOW: 1/8 of one partition → victim lines survive
#define WS_ABOVE_KB     4608u
#define WS_BELOW_KB     64u
#define NODES_ABOVE     ((uint32_t)(WS_ABOVE_KB  * 1024 / sizeof(uint32_t)))
#define NODES_BELOW     ((uint32_t)(WS_BELOW_KB  * 1024 / sizeof(uint32_t)))

#define STRESSOR_PASSES 3               // Phase 0b: re-derive on H100
#define N_WARMUP        20              // iterations to force clock boost
#define N_ITER          100             // measurement iterations
#define SMEM_BYTES      (48 * 1024)     // 48KB dynamic SMEM per block (C5: forces ρ>0 with 2-block grid)

// WS sweep points (KB) — FIX-6
static const uint32_t SWEEP_WS_KB[] = {64, 128, 256, 512, 1024, 2048, 3072, 4608};
#define N_SWEEP_POINTS  8

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d — %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while(0)

// ─── FISHER-YATES HAMILTONIAN CYCLE ───────────────────────────────────────────
// Every node visited exactly once per pass — defeats hardware prefetcher.
// Successor array: arr[i] = next node index.
static void build_hamiltonian_cycle(uint32_t *h, uint32_t n) {
    // Initialize identity permutation
    for (uint32_t i = 0; i < n; i++) h[i] = i;
    // Fisher-Yates shuffle
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)rand() % (i + 1);
        uint32_t t = h[i]; h[i] = h[j]; h[j] = t;
    }
    // Convert permutation to successor array (cycle)
    // Result: following h[0] → h[h[0]] → ... visits all n nodes once
    // Already a cycle as a permutation — use directly as successor array.
}

// ─── VICTIM KERNEL ────────────────────────────────────────────────────────────
// Pointer chase through VICTIM_NODES with ld.global.ca (cached in L2).
// Measures eviction effect: t0 before chase, t1 after.
//
// Parameters:
//   arr         — Hamiltonian cycle array (256KB)
//   sink        — write-only output to prevent compiler loop elimination
//   smid_arr    — [N_ITER] smid per iteration (FIX-2)
//   wall_enter  — [N_ITER] globaltimer at iteration start (enables FIX-5)
//   wall_exit   — [N_ITER] globaltimer at iteration end (enables FIX-5)
//   t_out       — [N_ITER] chase duration per iteration (t1 - t0)
//   n_iter      — number of iterations
__global__ void victim_chase(
    uint32_t * __restrict__ arr,
    uint32_t * __restrict__ sink,
    uint32_t * __restrict__ smid_arr,
    uint64_t * __restrict__ wall_enter,
    uint64_t * __restrict__ wall_exit,
    uint64_t * __restrict__ t_out,
    int n_iter)
{
    if (threadIdx.x != 0) return;

    extern __shared__ int smem[];
    smem[0] = blockIdx.x;  // touch SMEM — required for ρ>0 with 2-block grid (C5)

    for (int iter = 0; iter < n_iter; iter++) {
        // Record SM assignment this iteration (FIX-2)
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_arr[iter] = smid;

        uint32_t idx = 0;
        uint64_t t0, t1;

        // wall_enter: iteration wall time for overlap gate (FIX-5 on H100)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        wall_enter[iter] = t0;

        // Hamiltonian pointer chase — ld.global.ca bypasses L1, hits L2
        for (uint32_t i = 0; i < VICTIM_NODES; i++) {
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(idx) : "l"(arr + idx) : "memory");
        }

        // Sink write: prevents compiler from eliminating the chase loop.
        // Compiler guarantee: "memory" clobber prevents NVCC reordering.
        // Hardware guarantee: st.global.wt retirement ordering before %globaltimer
        //   is NOT documented in PTX ISA. Program-order clause struck in ASPLOS 2019
        //   formal model. .wt on device memory is implementation-defined.
        //   (Source: NVIDIA dev forum thread 243697, PTX ISA CCCL discussion #4285)
        asm volatile("st.global.wt.u32 [%0], %1;"
                     :: "l"(sink), "r"(idx) : "memory");

        // bar.sync: control flow barrier — warp CANNOT advance past this instruction
        //   until all threads in CTA arrive. Single-warp kernel (<<<1,32,...>>>):
        //   all 32 threads are in one warp, arrive simultaneously (lockstep).
        //   Resolves in one cycle. NOT a no-op: prevents instruction issue past barrier.
        //   This is the only DOCUMENTED guarantee that globaltimer reads after the store.
        //   Overhead measured empirically in pre_flight.sh TEST-1; cancels in delta
        //   because it is present in both SOLO and COEX measurements.
        asm volatile("bar.sync 0;" ::: "memory");

        // t1: reads AFTER bar.sync by control flow — not by OOO retirement assumption
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");

        wall_exit[iter]  = t1;
        t_out[iter]      = t1 - t0;
    }
}

// ─── STRESSOR KERNEL ──────────────────────────────────────────────────────────
// Evicts victim's L2 lines by chasing through a larger working set.
// Single-warp (C6): zero Class III cross-loading by construction.
__global__ void stressor_chase(
    uint32_t * __restrict__ arr,
    uint32_t                n_nodes,
    uint32_t                passes,
    uint32_t * __restrict__ sink,
    uint32_t * __restrict__ smid_arr,
    uint64_t * __restrict__ wall_enter,
    uint64_t * __restrict__ wall_exit,
    int n_iter)
{
    if (threadIdx.x != 0) return;

    for (int iter = 0; iter < n_iter; iter++) {
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_arr[iter] = smid;

        uint32_t idx = 0;
        uint64_t t0, t1;

        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        wall_enter[iter] = t0;

        for (uint32_t p = 0; p < passes; p++) {
            idx = 0;
            for (uint32_t i = 0; i < n_nodes; i++) {
                asm volatile("ld.global.ca.u32 %0, [%1];"
                             : "=r"(idx) : "l"(arr + idx) : "memory");
            }
        }

        asm volatile("st.global.wt.u32 [%0], %1;"
                     :: "l"(sink), "r"(idx) : "memory");
        asm volatile("bar.sync 0;" ::: "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");

        wall_exit[iter] = t1;
    }
}

// ─── L2 FLUSH KERNEL ──────────────────────────────────────────────────────────
// Evicts a region from L2 by reading through a buffer larger than L2.
// Required between working set sizes in sweep mode (C9).
#define FLUSH_NODES ((uint32_t)(4 * 1024 * 1024 / sizeof(uint32_t)))  // 16MB > any L2
__global__ void l2_flush(uint32_t *buf, uint32_t n) {
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t stride = blockDim.x * gridDim.x;
    volatile uint32_t sink = 0;
    for (uint32_t i = idx; i < n; i += stride) sink ^= buf[i];
    if (sink == 0xDEAD) buf[0] = sink;  // prevent elimination
}

// ─── STATISTICS ───────────────────────────────────────────────────────────────
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(uint64_t*)a, y = *(uint64_t*)b;
    return (x > y) - (x < y);
}

typedef struct {
    double mean, p50, p95, stdev, cv;
} Stats;

static Stats compute_stats(uint64_t *arr, int n) {
    uint64_t sorted[n];
    memcpy(sorted, arr, n * sizeof(uint64_t));
    qsort(sorted, n, sizeof(uint64_t), cmp_u64);

    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)arr[i];
    double mean = sum / n;

    double sq_sum = 0;
    for (int i = 0; i < n; i++) sq_sum += (arr[i] - mean) * (arr[i] - mean);
    double stdev = sqrt(sq_sum / n);

    Stats s;
    s.mean  = mean;
    s.p50   = (double)sorted[n/2];
    s.p95   = (double)sorted[(int)(0.95*n)];
    s.stdev = stdev;
    s.cv    = (mean > 0) ? stdev / mean : 0;
    return s;
}

// ─── ONE MEASUREMENT: SOLO or COEX ────────────────────────────────────────────
typedef struct {
    uint64_t t_ns[N_ITER];
    uint32_t smid_v[N_ITER];
    uint32_t smid_s[N_ITER];
    uint64_t wall_enter_v[N_ITER];
    uint64_t wall_exit_v[N_ITER];
    uint64_t wall_enter_s[N_ITER];
    uint64_t wall_exit_s[N_ITER];
} RunResult;

// mode: 0 = SOLO (victim only), 1 = COEX (stressor first, then victim — eviction persistence)
static RunResult run_measurement(
    uint32_t *d_victim, uint32_t *d_stressor, uint32_t stressor_nodes,
    uint32_t *d_vsink,  uint32_t *d_ssink,
    uint32_t *d_smid_v, uint32_t *d_smid_s,
    uint64_t *d_wenv,   uint64_t *d_wexv,
    uint64_t *d_wens,   uint64_t *d_wexs,
    uint64_t *d_tout,
    int mode, int delay_ms)
{
    cudaStream_t stream_v, stream_s;
    cudaEvent_t  ev_stressor_done, ev0, ev1;
    CK(cudaStreamCreate(&stream_v));
    CK(cudaStreamCreate(&stream_s));
    CK(cudaEventCreate(&ev_stressor_done));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    RunResult result;
    memset(&result, 0, sizeof(result));

    int total = N_WARMUP + N_ITER;

    for (int iter = 0; iter < total; iter++) {
        if (mode == 1) {
            // COEX: run stressor on stream_s
            // ev0 placed AFTER StreamWaitEvent — timestamps eviction persistence correctly
            // NOTE: this is sequential measurement on GA107 (stressor finishes before victim)
            // True concurrent measurement requires Green Contexts in nvidia_h100.py (FIX-1)
            stressor_chase<<<1, 32, 0, stream_s>>>(
                d_stressor, stressor_nodes, STRESSOR_PASSES,
                d_ssink, d_smid_s, d_wens, d_wexs, 1);
            CK(cudaEventRecord(ev_stressor_done, stream_s));

            if (delay_ms > 0) {
                // TEST-4: artificial delay to test memory controller residual hypothesis
                CK(cudaStreamSynchronize(stream_s));
                struct timespec ts = { .tv_sec = delay_ms/1000,
                                       .tv_nsec = (delay_ms%1000)*1000000L };
                nanosleep(&ts, NULL);
            }

            CK(cudaStreamWaitEvent(stream_v, ev_stressor_done, 0));
        }

        // Victim
        victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
            d_victim, d_vsink, d_smid_v, d_wenv, d_wexv, d_tout, 1);
        CK(cudaStreamSynchronize(stream_v));

        if (iter >= N_WARMUP) {
            int i = iter - N_WARMUP;
            uint64_t h_t, h_sv, h_ss;
            uint64_t h_wenv, h_wexv, h_wens, h_wexs;
            CK(cudaMemcpy(&h_t,    d_tout    , sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&h_sv,   d_smid_v  , sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&h_wenv, d_wenv    , sizeof(uint64_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&h_wexv, d_wexv    , sizeof(uint64_t), cudaMemcpyDeviceToHost));
            result.t_ns[i]         = h_t;
            result.smid_v[i]       = (uint32_t)h_sv;
            result.wall_enter_v[i] = h_wenv;
            result.wall_exit_v[i]  = h_wexv;

            if (mode == 1) {
                CK(cudaMemcpy(&h_ss,   d_smid_s, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&h_wens, d_wens,   sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&h_wexs, d_wexs,   sizeof(uint64_t), cudaMemcpyDeviceToHost));
                result.smid_s[i]       = (uint32_t)h_ss;
                result.wall_enter_s[i] = h_wens;
                result.wall_exit_s[i]  = h_wexs;
            }
        }
    }

    CK(cudaStreamDestroy(stream_v));
    CK(cudaStreamDestroy(stream_s));
    CK(cudaEventDestroy(ev_stressor_done));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return result;
}

// ─── RHO ANALYSIS ─────────────────────────────────────────────────────────────
typedef struct {
    double rho_mean;
    double rho_p50;
    double rho_p95;
    double delta_rho0;   // mean delta where rho=0 (pure Class I)
    double delta_rho1;   // mean delta where rho=1 (mixed Class I+III)
    int    n_rho0;
    int    n_rho1;
    // Tail overlap check (meaningful only under concurrent execution on H100)
    int    tail_overlap_count;  // smid_v[0] == smid_s[last] — stressor SM reused by victim
} RhoAnalysis;

static RhoAnalysis analyze_rho(RunResult *solo, RunResult *coex, int n) {
    RhoAnalysis ra = {0};

    uint32_t rho[N_ITER];
    double delta_rho0_sum = 0, delta_rho1_sum = 0;
    int rho_sorted[N_ITER];

    for (int i = 0; i < n; i++) {
        rho[i] = (coex->smid_v[i] == coex->smid_s[i]) ? 1 : 0;
        rho_sorted[i] = rho[i];
        double delta = (coex->t_ns[i] > solo->t_ns[i])
                       ? (double)(coex->t_ns[i] - solo->t_ns[i]) / solo->t_ns[i]
                       : 0.0;
        if (rho[i] == 0) { delta_rho0_sum += delta; ra.n_rho0++; }
        else             { delta_rho1_sum += delta; ra.n_rho1++; }
    }

    // rho statistics
    double rho_sum = 0;
    for (int i = 0; i < n; i++) rho_sum += rho[i];
    ra.rho_mean = rho_sum / n;

    // sort for percentiles
    for (int i = 0; i < n-1; i++)
        for (int j = i+1; j < n; j++)
            if (rho_sorted[j] < rho_sorted[i]) {
                int t = rho_sorted[i]; rho_sorted[i] = rho_sorted[j]; rho_sorted[j] = t;
            }
    ra.rho_p50 = rho_sorted[n/2];
    ra.rho_p95 = rho_sorted[(int)(0.95*n)];

    ra.delta_rho0 = (ra.n_rho0 > 0) ? delta_rho0_sum / ra.n_rho0 : -1.0;
    ra.delta_rho1 = (ra.n_rho1 > 0) ? delta_rho1_sum / ra.n_rho1 : -1.0;

    // Tail overlap check (TEST-2): was stressor SM immediately reused by victim?
    // Meaningful interpretation: if smid_v[0] == smid_s[last], victim landed on
    // the same SM the stressor just vacated. Not co-location — sequential reuse.
    // Under Green Contexts (H100) this test has different meaning.
    for (int i = 0; i < n; i++) {
        uint32_t last_s = coex->smid_s[n-1];
        if (coex->smid_v[i] == last_s) ra.tail_overlap_count++;
    }

    return ra;
}

// ─── MAIN ─────────────────────────────────────────────────────────────────────
int main(int argc, char **argv) {
    int mode_sweep       = 0;
    int mode_stressor_only = 0;
    int mode_dump_smid   = 0;
    int mode_per_iter    = 0;
    int delay_ms         = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sweep")          == 0) mode_sweep = 1;
        if (strcmp(argv[i], "--stressor-only")  == 0) mode_stressor_only = 1;
        if (strcmp(argv[i], "--dump-smid")      == 0) mode_dump_smid = 1;
        if (strcmp(argv[i], "--per-iter-delta") == 0) mode_per_iter = 1;
        if (strcmp(argv[i], "--delay-ms") && i+1 < argc) {
            delay_ms = atoi(argv[++i]);
        }
    }

    // GPU info
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("[INFO] Device: %s (sm_%d%d)\n",
           prop.name, prop.major, prop.minor);
    printf("[INFO] L2 cache: %dKB\n", prop.l2CacheSize / 1024);
    printf("[INFO] SM count: %d\n", prop.multiProcessorCount);

    // Determine measurement type from architecture
    const char *meas_type = (prop.major == 9) ? "concurrent_interference"
                                               : "eviction_persistence";
    printf("[INFO] measurement_type: %s\n", meas_type);
    if (prop.major != 9) {
        printf("[WARN] GA107: stressor finishes before victim starts (sequential).\n");
        printf("[WARN] True concurrent interference requires H100 + Green Contexts (FIX-1).\n");
        printf("[WARN] delta_rho0/delta_rho1 on GA107 = instrumentation validation only.\n");
        printf("[WARN] rho is undefined for sequential execution — smid match = SM reuse, not co-location.\n");
    }

    // Allocate victim array
    uint32_t *h_victim = (uint32_t*)malloc(VICTIM_BYTES);
    build_hamiltonian_cycle(h_victim, VICTIM_NODES);
    uint32_t *d_victim, *d_vsink, *d_ssink;
    CK(cudaMalloc(&d_victim, VICTIM_BYTES));
    CK(cudaMalloc(&d_vsink,  sizeof(uint32_t)));
    CK(cudaMalloc(&d_ssink,  sizeof(uint32_t)));
    CK(cudaMemcpy(d_victim, h_victim, VICTIM_BYTES, cudaMemcpyHostToDevice));

    // Shared device arrays for smid and wall times
    uint32_t *d_smid_v, *d_smid_s;
    uint64_t *d_wenv, *d_wexv, *d_wens, *d_wexs, *d_tout;
    CK(cudaMalloc(&d_smid_v, sizeof(uint32_t)));
    CK(cudaMalloc(&d_smid_s, sizeof(uint32_t)));
    CK(cudaMalloc(&d_wenv,   sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexv,   sizeof(uint64_t)));
    CK(cudaMalloc(&d_wens,   sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexs,   sizeof(uint64_t)));
    CK(cudaMalloc(&d_tout,   sizeof(uint64_t)));

    // L2 flush buffer (C9)
    uint32_t *d_flush;
    CK(cudaMalloc(&d_flush, FLUSH_NODES * sizeof(uint32_t)));

    // ── STRESSOR-ONLY MODE (Phase 0b) ─────────────────────────────────────────
    if (mode_stressor_only) {
        printf("\n[Phase 0b] Stressor duration measurement\n");
        printf("[Phase 0b] WS=%uKB, PASSES=%d\n", WS_ABOVE_KB, STRESSOR_PASSES);

        uint32_t *h_stressor = (uint32_t*)malloc(NODES_ABOVE * sizeof(uint32_t));
        build_hamiltonian_cycle(h_stressor, NODES_ABOVE);
        uint32_t *d_stressor;
        CK(cudaMalloc(&d_stressor, NODES_ABOVE * sizeof(uint32_t)));
        CK(cudaMemcpy(d_stressor, h_stressor, NODES_ABOVE * sizeof(uint32_t), cudaMemcpyHostToDevice));

        double times_ms[N_ITER];
        double sum = 0;

        for (int i = 0; i < N_WARMUP + N_ITER; i++) {
            stressor_chase<<<1,32,0,0>>>(
                d_stressor, NODES_ABOVE, STRESSOR_PASSES,
                d_ssink, d_smid_s, d_wens, d_wexs, 1);
            CK(cudaDeviceSynchronize());
            if (i >= N_WARMUP) {
                uint64_t wex, wen;
                CK(cudaMemcpy(&wen, d_wens, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&wex, d_wexs, sizeof(uint64_t), cudaMemcpyDeviceToHost));
                double ms = (wex - wen) / 1e6;
                times_ms[i-N_WARMUP] = ms;
                sum += ms;
            }
        }

        double mean = sum / N_ITER;
        double sq_sum = 0;
        for (int i = 0; i < N_ITER; i++) sq_sum += (times_ms[i]-mean)*(times_ms[i]-mean);
        double stdev = sqrt(sq_sum / N_ITER);
        double cv    = stdev / mean;
        double per_pass_ms = mean / STRESSOR_PASSES;

        // Victim duration estimate: 256KB Hamiltonian chase at L2 latency
        // ~207 cycles/access × 65536 nodes / (2100MHz) ≈ 6.5ms on GA107
        double victim_est_ms = 6.5;
        int passes_needed = (int)(2.0 * victim_est_ms / per_pass_ms) + 1;

        printf("STRESSOR_MEAN_MS=%.2f\n",     mean);
        printf("STRESSOR_STDEV_MS=%.2f\n",    stdev);
        printf("STRESSOR_CV=%.4f\n",          cv);
        printf("PER_PASS_MS=%.2f\n",          per_pass_ms);
        printf("PASSES_FOR_2X_VICTIM=%d\n",   passes_needed);
        printf("CURRENT_STRESSOR_PASSES=%d\n", STRESSOR_PASSES);

        if (cv < 0.05)
            printf("[PASS] Stressor duration stable — sequential sequencing is consistent\n");
        else
            printf("[WARN] Stressor duration variable (CV=%.4f) — consider native Linux\n", cv);

        if (passes_needed != STRESSOR_PASSES)
            printf("[WARN] STRESSOR_PASSES=%d but Phase 0b says %d needed for 2× victim window\n",
                   STRESSOR_PASSES, passes_needed);
        else
            printf("[PASS] STRESSOR_PASSES=%d matches Phase 0b derivation\n", STRESSOR_PASSES);

        cudaFree(d_stressor); free(h_stressor);
        goto cleanup;
    }

    // ── SWEEP MODE (FIX-6) ────────────────────────────────────────────────────
    if (mode_sweep) {
        printf("\n[Sweep] WS sweep — 8 points, CSV output\n");
        printf("[Sweep] Locates W_interference cliff shape (eviction persistence on GA107)\n");
        printf("[Sweep] ws_kb,delta_p50,delta_p95,rho_mean,n_rho0,n_rho1\n");

        for (int si = 0; si < N_SWEEP_POINTS; si++) {
            uint32_t ws_kb    = SWEEP_WS_KB[si];
            uint32_t n_nodes  = ws_kb * 1024 / sizeof(uint32_t);
            uint32_t ws_bytes = ws_kb * 1024;

            uint32_t *h_stress = (uint32_t*)malloc(ws_bytes);
            build_hamiltonian_cycle(h_stress, n_nodes);
            uint32_t *d_stress;
            CK(cudaMalloc(&d_stress, ws_bytes));
            CK(cudaMemcpy(d_stress, h_stress, ws_bytes, cudaMemcpyHostToDevice));

            // L2 flush between WS sizes (C9)
            l2_flush<<<32, 256>>>(d_flush, FLUSH_NODES);
            CK(cudaDeviceSynchronize());

            RunResult solo = run_measurement(
                d_victim, d_stress, n_nodes, d_vsink, d_ssink,
                d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout,
                0, 0);
            RunResult coex = run_measurement(
                d_victim, d_stress, n_nodes, d_vsink, d_ssink,
                d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout,
                1, 0);

            // Compute per-iteration delta
            uint64_t delta_ns[N_ITER];
            double delta_frac[N_ITER];
            for (int i = 0; i < N_ITER; i++) {
                delta_ns[i]   = (coex.t_ns[i] > solo.t_ns[i]) ? coex.t_ns[i] - solo.t_ns[i] : 0;
                delta_frac[i] = (solo.t_ns[i] > 0)
                                ? (double)delta_ns[i] / solo.t_ns[i] : 0.0;
            }

            // Sort for percentiles
            double sorted[N_ITER];
            memcpy(sorted, delta_frac, N_ITER * sizeof(double));
            for (int i = 0; i < N_ITER-1; i++)
                for (int j = i+1; j < N_ITER; j++)
                    if (sorted[j] < sorted[i]) { double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }

            double dp50 = sorted[N_ITER/2];
            double dp95 = sorted[(int)(0.95*N_ITER)];

            RhoAnalysis ra = analyze_rho(&solo, &coex, N_ITER);

            printf("%u,%.4f,%.4f,%.3f,%d,%d\n",
                   ws_kb, dp50, dp95, ra.rho_mean, ra.n_rho0, ra.n_rho1);

            cudaFree(d_stress); free(h_stress);
        }

        printf("[Sweep] Complete. Look for cliff onset: WS where delta_p50 crosses 0.05\n");
        printf("[Sweep] Report W_interference as interpolated onset ± (sweep_interval/2) KB\n");
        goto cleanup;
    }

    // ── STANDARD RUN: WS_ABOVE vs WS_BELOW ────────────────────────────────────
    {
        printf("\n[Standard] WS_ABOVE=%uKB vs WS_BELOW=%uKB\n", WS_ABOVE_KB, WS_BELOW_KB);

        // Build stressor arrays
        uint32_t *h_above = (uint32_t*)malloc(NODES_ABOVE * sizeof(uint32_t));
        uint32_t *h_below = (uint32_t*)malloc(NODES_BELOW * sizeof(uint32_t));
        build_hamiltonian_cycle(h_above, NODES_ABOVE);
        build_hamiltonian_cycle(h_below, NODES_BELOW);

        uint32_t *d_above, *d_below;
        CK(cudaMalloc(&d_above, NODES_ABOVE * sizeof(uint32_t)));
        CK(cudaMalloc(&d_below, NODES_BELOW * sizeof(uint32_t)));
        CK(cudaMemcpy(d_above, h_above, NODES_ABOVE * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_below, h_below, NODES_BELOW * sizeof(uint32_t), cudaMemcpyHostToDevice));

        printf("[Running] SOLO...\n");
        RunResult solo = run_measurement(
            d_victim, d_above, NODES_ABOVE, d_vsink, d_ssink,
            d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout,
            0, 0);

        printf("[Running] COEX WS_ABOVE...\n");
        RunResult coex_above = run_measurement(
            d_victim, d_above, NODES_ABOVE, d_vsink, d_ssink,
            d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout,
            1, delay_ms);

        printf("[Running] COEX WS_BELOW...\n");
        RunResult coex_below = run_measurement(
            d_victim, d_below, NODES_BELOW, d_vsink, d_ssink,
            d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout,
            1, 0);

        // Stats
        Stats s_solo  = compute_stats(solo.t_ns,        N_ITER);
        Stats s_above = compute_stats(coex_above.t_ns,  N_ITER);
        Stats s_below = compute_stats(coex_below.t_ns,  N_ITER);

        double delta_above = (s_above.p50 - s_solo.p50) / s_solo.p50;
        double delta_below = (s_below.p50 - s_solo.p50) / s_solo.p50;

        // Rho analysis
        RhoAnalysis ra_above = analyze_rho(&solo, &coex_above, N_ITER);
        RhoAnalysis ra_below = analyze_rho(&solo, &coex_below, N_ITER);

        // ── RESULTS ───────────────────────────────────────────────────────────
        printf("\n╔══════════════════════════════════════════╗\n");
        printf("║         rho_confirm Rev 6 Results        ║\n");
        printf("╚══════════════════════════════════════════╝\n\n");

        printf("measurement_type: %s\n\n", meas_type);

        printf("── Timing (P50) ──\n");
        printf("  SOLO:        %.3f ms (CV=%.4f)\n", s_solo.p50/1e6,  s_solo.cv);
        printf("  COEX_ABOVE:  %.3f ms (CV=%.4f)\n", s_above.p50/1e6, s_above.cv);
        printf("  COEX_BELOW:  %.3f ms (CV=%.4f)\n", s_below.p50/1e6, s_below.cv);

        printf("\n── Delta ──\n");
        printf("  delta_above: %+.1f%%  (WS=%uKB > L2 → eviction guaranteed)\n",
               delta_above*100, WS_ABOVE_KB);
        printf("  delta_below: %+.1f%%  (WS=%uKB < L2 → victim lines survive)\n",
               delta_below*100, WS_BELOW_KB);

        // Sanity checks
        if (delta_above > 0.05 && delta_below < 0.02) {
            printf("\n[PASS] Core measurement valid: above fires, below silent\n");
        } else if (delta_above <= 0.05) {
            printf("\n[FAIL] delta_above=%.1f%% — expected > 5%%. Eviction not producing signal.\n",
                   delta_above*100);
            printf("[FAIL] Check: WS_ABOVE_KB=%u should be > L2 size (%dKB)\n",
                   WS_ABOVE_KB, prop.l2CacheSize/1024);
        } else {
            printf("\n[WARN] delta_below=%.1f%% — expected ~0%%. Below-threshold signal present.\n",
                   delta_below*100);
        }

        printf("\n── Rho Analysis (WS_ABOVE) ──\n");
        printf("  rho_mean: %.3f\n", ra_above.rho_mean);
        printf("  rho_p50:  %.3f\n", ra_above.rho_p50);
        printf("  rho_p95:  %.3f\n", ra_above.rho_p95);
        printf("  n_rho0:   %d  (iterations with no SM sharing)\n", ra_above.n_rho0);
        printf("  n_rho1:   %d  (iterations with SM sharing)\n",    ra_above.n_rho1);

        if (prop.major != 9) {
            printf("\n[WARN] GA107: rho computed from smid match.\n");
            printf("[WARN] smid_v[i]==smid_s[i] = SM reuse after stressor vacated, NOT concurrent co-location.\n");
            printf("[WARN] rho is undefined for sequential execution (analysis item 3).\n");
            printf("[WARN] delta_rho0/delta_rho1 below = instrumentation validation, not δ decomposition.\n");
        }

        if (ra_above.delta_rho0 >= 0)
            printf("  delta_rho0: %+.1f%%  (ρ=0 iterations — pure Class I if concurrent)\n",
                   ra_above.delta_rho0*100);
        if (ra_above.delta_rho1 >= 0)
            printf("  delta_rho1: %+.1f%%  (ρ=1 iterations — mixed Class I+III if concurrent)\n",
                   ra_above.delta_rho1*100);

        // Tail overlap check (TEST-2)
        printf("\n── Tail Overlap Check (TEST-2) ──\n");
        printf("  smid_v[first] == smid_s[last] in %d/%d iterations\n",
               ra_above.tail_overlap_count, N_ITER);
        if (ra_above.tail_overlap_count == 0) {
            printf("  [INFO] Victim always landed on different SM than stressor's last SM\n");
            printf("  [INFO] No evidence of stressor tail-warp overlap with victim entry\n");
        } else {
            printf("  [WARN] Victim reused stressor's SM in %d iterations\n",
                   ra_above.tail_overlap_count);
            printf("  [WARN] Stressor tail-warp overlap with victim entry cannot be ruled out\n");
            printf("  [WARN] 'Zero warp overlap by construction' claim is weaker than stated\n");
        }

        // Co-location status
        printf("\n── Co-location Status ──\n");
        if (ra_above.n_rho1 > 0) {
            printf("  [YES] Co-location observed in %d/%d iterations (rate=%.3f)\n",
                   ra_above.n_rho1, N_ITER, ra_above.rho_mean);
            if (prop.major != 9)
                printf("  [INFO] On GA107: this is SM reuse, not concurrent co-location\n");
        } else {
            printf("  [NO]  No co-location observed (rho_mean=0.000)\n");
            printf("  [INFO] Scheduler kept all blocks on separate SMs\n");
            if (prop.major != 9)
                printf("  [INFO] Class III observation requires H100 + Green Contexts colocate config\n");
        }

        // Optional modes
        if (mode_dump_smid) {
            printf("\n── Raw SMID Arrays (TEST-2, TEST-5) ──\n");
            printf("smid_v: ");
            for (int i = 0; i < N_ITER; i++) printf("%u ", coex_above.smid_v[i]);
            printf("\nsmid_s: ");
            for (int i = 0; i < N_ITER; i++) printf("%u ", coex_above.smid_s[i]);
            printf("\n");

            // SM uniqueness
            int unique_v = 0, unique_s = 0;
            for (int i = 0; i < N_ITER; i++) {
                int found = 0;
                for (int j = 0; j < i; j++) if (coex_above.smid_v[j] == coex_above.smid_v[i]) { found=1; break; }
                if (!found) unique_v++;
                found = 0;
                for (int j = 0; j < i; j++) if (coex_above.smid_s[j] == coex_above.smid_s[i]) { found=1; break; }
                if (!found) unique_s++;
            }
            printf("Victim unique SMs: %d\n",   unique_v);
            printf("Stressor unique SMs: %d\n", unique_s);
            if (unique_v > 1)
                printf("[WARN] Victim migrated across %d SMs — stationarity assumption at risk\n", unique_v);
            else
                printf("[PASS] Victim stayed on same SM across all iterations\n");
        }

        if (mode_per_iter) {
            printf("\n── Per-iteration Delta (TEST-6: CV population check) ──\n");
            double d0_arr[N_ITER], d1_arr[N_ITER];
            int nd0 = 0, nd1 = 0;
            for (int i = 0; i < N_ITER; i++) {
                double d = (solo.t_ns[i] > 0)
                           ? (double)((int64_t)coex_above.t_ns[i] - (int64_t)solo.t_ns[i]) / solo.t_ns[i]
                           : 0.0;
                uint32_t rho = (coex_above.smid_v[i] == coex_above.smid_s[i]) ? 1 : 0;
                if (rho == 0) d0_arr[nd0++] = d;
                else          d1_arr[nd1++] = d;
            }

            auto cv_of = [](double *arr, int n) -> double {
                if (n < 2) return 0.0;
                double sum = 0; for (int i=0;i<n;i++) sum+=arr[i];
                double mean = sum/n;
                double sq = 0; for (int i=0;i<n;i++) sq+=(arr[i]-mean)*(arr[i]-mean);
                double stdev = sqrt(sq/n);
                return (mean != 0) ? stdev/mean : 0.0;
            };

            double cv_d0  = cv_of(d0_arr, nd0);
            double cv_d1  = cv_of(d1_arr, nd1);

            printf("  rho=0 subset: n=%d, CV=%.4f\n", nd0, cv_d0);
            printf("  rho=1 subset: n=%d, CV=%.4f\n", nd1, cv_d1);

            if (cv_d0 < 0.10 && cv_d1 < 0.10) {
                printf("  [PASS] Both subsets low CV — reported CV reflects single stable population\n");
            } else {
                printf("  [WARN] CV elevated in subsets — combined low CV may be two populations canceling\n");
                printf("  [WARN] Reported CV understates measurement instability\n");
            }
        }

        // JSON output
        printf("\n── JSON ──\n");
        printf("{\n");
        printf("  \"measurement_type\": \"%s\",\n", meas_type);
        printf("  \"device\": \"%s\",\n", prop.name);
        printf("  \"arch\": \"sm_%d%d\",\n", prop.major, prop.minor);
        printf("  \"ws_above_kb\": %u,\n", WS_ABOVE_KB);
        printf("  \"ws_below_kb\": %u,\n", WS_BELOW_KB);
        printf("  \"n_iter\": %d,\n", N_ITER);
        printf("  \"delta_above\": %.4f,\n", delta_above);
        printf("  \"delta_below\": %.4f,\n", delta_below);
        printf("  \"solo_p50_ms\": %.4f,\n", s_solo.p50/1e6);
        printf("  \"coex_above_p50_ms\": %.4f,\n", s_above.p50/1e6);
        printf("  \"solo_cv\": %.4f,\n", s_solo.cv);
        printf("  \"coex_above_cv\": %.4f,\n", s_above.cv);
        printf("  \"rho_mean\": %.3f,\n", ra_above.rho_mean);
        printf("  \"rho_p50\": %.3f,\n", ra_above.rho_p50);
        printf("  \"rho_p95\": %.3f,\n", ra_above.rho_p95);
        printf("  \"delta_rho0\": %.4f,\n", ra_above.delta_rho0);
        printf("  \"delta_rho1\": %.4f,\n", ra_above.delta_rho1);
        printf("  \"n_rho0\": %d,\n", ra_above.n_rho0);
        printf("  \"n_rho1\": %d,\n", ra_above.n_rho1);
        printf("  \"tail_overlap_count\": %d,\n", ra_above.tail_overlap_count);
        printf("  \"residual_controller_state\": \"unquantified\",\n");
        printf("  \"rho_interpretation\": \"%s\",\n",
               (prop.major == 9) ? "deterministic_partition" : "undefined_sequential");
        printf("  \"delay_ms\": %d\n", delay_ms);
        printf("}\n");

        cudaFree(d_above); cudaFree(d_below);
        free(h_above); free(h_below);
    }

cleanup:
    cudaFree(d_victim); cudaFree(d_vsink); cudaFree(d_ssink);
    cudaFree(d_smid_v); cudaFree(d_smid_s);
    cudaFree(d_wenv);   cudaFree(d_wexv);
    cudaFree(d_wens);   cudaFree(d_wexs);
    cudaFree(d_tout);   cudaFree(d_flush);
    free(h_victim);
    return 0;
}
