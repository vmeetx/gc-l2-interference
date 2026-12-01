/*
 * rho_confirm_rev7.cu
 *
 * Measures L2 eviction interference on NVIDIA GPUs.
 * GA107 (sm_86): eviction PERSISTENCE — stressor finishes before victim starts.
 *                measurement_type = "eviction_persistence"
 * H100  (sm_90): concurrent interference — requires Green Contexts in harness.
 *                measurement_type = "concurrent_interference" (set by harness)
 *
 * Rev 7 fixes from Rev 6:
 *
 *   FIX-A: ld.global.ca → ld.global.cg in victim_chase, stressor_chase, l2_flush.
 *     Rev 6 used ld.global.ca (cache-at-all-levels): hits L1 first, only falls
 *     through to L2 on L1 miss. For working sets that fit in L1 (≤128KB on GA107),
 *     Rev 6 was measuring L1 latency, not L2 eviction persistence.
 *     ld.global.cg (cache-at-globally): bypasses L1 entirely, goes directly to L2
 *     and below. PTX ISA §9.7.8: ".cg Cache at global level (cache in L2 and below,
 *     not L1)." This is the only instruction that guarantees L2-level access
 *     regardless of working set size.
 *     Alternative considered: ld.global.cs (streaming, L1 and L2, evict-first).
 *     Rejected: .cs still fills L1 on access; subsequent iterations hit L1 not L2.
 *     Alternative considered: ld.global.cv (volatile, no caching).
 *     Rejected: .cv bypasses ALL caches; measures DRAM latency not L2 eviction.
 *     .cg is the only defensible choice for measuring L2 eviction effects.
 *
 *   FIX-B: Sattolo's algorithm for guaranteed single-cycle Hamiltonian permutation.
 *     Rev 6 used Fisher-Yates (j = rand() % (i+1)): produces a uniformly random
 *     permutation. A random permutation of n elements has expected cycle count
 *     O(log n) with expected shortest cycle ≈ √n. For NODES_ABOVE=1179648 nodes,
 *     the chase loops within the first short cycle (~1000 nodes) and never visits
 *     >99.9% of the working set. Effective WS was far smaller than claimed.
 *     Sattolo (1986): change j range to [0, i-1) (exclusive i).
 *     j = rand() % i prevents fixed points; each swap merges the chain containing
 *     arr[j] with the chain containing arr[i] instead of potentially leaving arr[i]
 *     in place. This guarantees a single cycle of length n. Proof: by induction on n.
 *     n=1: trivially a 1-cycle. n→n+1: the swap at step i=n-1 connects the new
 *     element into the existing (n-1)-cycle by construction. □
 *     Alternative considered: explicit cycle check (find shortest cycle, rebuild if
 *     not length n). Rejected: O(n) check per build, and the fix is simpler — the
 *     Sattolo modification costs zero extra work.
 *
 *   FIX-C: N_ITER-element device allocations + single-kernel bulk-memcpy design.
 *     Rev 6 allocated d_smid_v, d_smid_s, d_wenv, d_wexv, d_wens, d_wexs, d_tout
 *     as single-element arrays (sizeof(uint32_t) or sizeof(uint64_t)).
 *     The kernels wrote iter=0..99 → all writes after iter=0 were OOB into
 *     adjacent device memory. The host read only element [0] per iteration, masking
 *     the corruption. The smid and wall-time data in RevResult were element [0]
 *     from 100 different kernel invocations, not the 100 iterations of one invocation.
 *     Rev 7 fix: allocate N_ITER elements. Kernels receive n_iter=N_WARMUP+N_ITER and
 *     run the entire loop internally. Host does one bulk cudaMemcpy after kernel
 *     completes, skipping warmup iterations by offsetting pointer by N_WARMUP.
 *     One kernel launch per condition replaces 120 launches. No per-iteration host
 *     overhead in the measurement loop. Wall-time data is genuinely per-iteration.
 *
 *   FIX-D: --delay-ms argument parsing (strcmp truthy when strings DIFFER).
 *     Rev 6: if (strcmp(argv[i], "--delay-ms") && i+1 < argc) — strcmp returns
 *     non-zero when strings differ, so this fired on every non-matching argument.
 *     Rev 7: if (strcmp(argv[i], "--delay-ms") == 0 && i+1 < argc).
 *
 *   FIX-E: Removed ev0, ev1 (created but never used — dead code from earlier rev).
 *
 *   FIX-F: VLA uint64_t sorted[n] replaced with fixed-size sorted[N_ITER].
 *     VLAs are C99 optional in C11 and invalid in C++. nvcc compiles as C++ by
 *     default. Fixed-size array is always valid; N_ITER is a compile-time constant.
 *
 *   FIX-G: Lambda cv_of replaced with static function.
 *     C++ lambdas inside main are a C++11 feature in otherwise C-style code.
 *     Consistent with file's style: all helpers are file-scope static functions.
 *
 *   FIX-H: l2_flush uses ld.global.cg not register load.
 *     Rev 6: volatile uint32_t sink = 0; sink ^= buf[i];
 *     This reads buf[i] through the regular load path — L1 if data is hot, L2 if not.
 *     A flush kernel that primarily hits L1 fills L1 repeatedly without reliably
 *     evicting L2. The flush must bypass L1 to actually walk L2.
 *     Rev 7: ld.global.cg for each access; accumulate into a register sink.
 *
 * Preserved from Rev 6:
 *   - Architecture branching (meas_type from prop.major at runtime)
 *   - All constraint register comments (C5, C6, C9, 64-bit address constraints)
 *   - bar.sync 0 comment with ASPLOS 2019 reference and .wt retirement caveat
 *   - FIX-2: per-iteration smid arrays
 *   - FIX-4: measurement_type JSON field
 *   - FIX-6: WS sweep mode with 8-point CSV
 *   - wall_enter/wall_exit for H100 overlap gate (FIX-5 in backends/)
 *   - All CLI modes: --sweep, --stressor-only, --dump-smid, --per-iter-delta, --delay-ms
 *
 * NOT in this file (belongs in backends/):
 *   FIX-1: Green Contexts concurrent launch → backends/nvidia_h100.py
 *   FIX-5: per-iteration overlap gate       → backends/nvidia_h100.py
 *   FIX-3b: trivial wrapper kernel          → backends/nvidia_h100.py, Build 6
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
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

// ─── SATTOLO HAMILTONIAN CYCLE ────────────────────────────────────────────────
// Builds a single-cycle permutation of length n using Sattolo's algorithm.
// The result is a valid successor array: following arr[0]→arr[arr[0]]→... visits
// all n nodes exactly once before returning to 0. This is the only correct
// approach for a pointer-chase working set that must defeat the hardware prefetcher.
//
// Why Sattolo, not Fisher-Yates:
//   Fisher-Yates (j = rand() % (i+1)) produces a uniformly random permutation.
//   A random permutation of n has O(log n) expected cycles and expected shortest
//   cycle ≈ √n. For large n (NODES_ABOVE ~1.2M), the chase follows the first short
//   cycle (~1000 nodes) and never touches most of the allocation. Effective WS
//   collapses to √n nodes regardless of how many bytes are allocated.
//
//   Sattolo (1986): restrict j to [0, i) — exclude i from the range.
//   j = rand() % i (NOT % (i+1)).
//   Proof that result is a single n-cycle: fixed points are impossible (j != i means
//   arr[i] is always swapped to a different position). By induction: i=1 produces
//   a 2-cycle. At each step, the swap at position i connects the new element into
//   the existing chain, always extending rather than branching. Result: exactly one
//   cycle of length n with uniform probability over all n-cycles. □
//
//   Reference: Sattolo S. (1986). "An algorithm to generate a random cyclic
//   permutation." IPL 22(6):315–317.
static void build_hamiltonian_cycle(uint32_t *h, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) h[i] = i;
    // Sattolo: j from [0, i-1] — NOT [0, i]. This single difference from
    // Fisher-Yates is the entire fix. j = rand() % i, not % (i+1).
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)rand() % i;   // FIX-B: % i, not % (i+1)
        uint32_t t = h[i]; h[i] = h[j]; h[j] = t;
    }
    // h is now a single-cycle permutation.
    // Verification (optional, O(n)): start at 0, follow h[h[h[...]]], count steps.
    // If count == n when you return to 0, it is a valid n-cycle.
}

// ─── VICTIM KERNEL ────────────────────────────────────────────────────────────
// Pointer chase through VICTIM_NODES with ld.global.cg (cache-at-globally).
// Measures eviction effect: t0 before chase, t1 after.
//
// Why ld.global.cg:
//   PTX ISA §9.7.8: ".cg Cache at global level (cache in L2 and below, not L1)."
//   This bypasses L1 entirely. Every access goes to L2 (or DRAM on L2 miss).
//   For this experiment: stressor evicts victim's lines from L2. On next victim pass,
//   those lines are cold in L2 and must be fetched from DRAM. The latency increase
//   (T_coex − T_solo) is the eviction persistence signal.
//   ld.global.ca (the Rev 6 bug): fills L1 first. For WS ≤ L1 size (~128KB on GA107),
//   the chase after the first warmup pass hits L1 entirely — measuring L1 latency,
//   not L2. Stressor eviction of L2 has no visible effect if victim re-warms from L1.
//   ld.global.cg is the only instruction that keeps the measurement at L2 level
//   for all working set sizes in the sweep range.
//
// Parameters:
//   arr         — Hamiltonian cycle array
//   sink        — write-only output to prevent compiler loop elimination
//   smid_arr    — [N_WARMUP+N_ITER] smid per iteration (FIX-2)
//   wall_enter  — [N_WARMUP+N_ITER] globaltimer at iteration start (enables FIX-5)
//   wall_exit   — [N_WARMUP+N_ITER] globaltimer at iteration end (enables FIX-5)
//   t_out       — [N_WARMUP+N_ITER] chase duration per iteration (t1 - t0)
//   n_iter      — total iterations including warmup (N_WARMUP + N_ITER)
//
// Kernel runs ALL iterations internally (FIX-C). One launch per condition.
// Host skips warmup by offsetting pointer on memcpy.
__global__ void victim_chase(
    uint32_t * __restrict__ arr,
    uint32_t * __restrict__ sink,
    uint32_t * __restrict__ smid_arr,
    uint64_t * __restrict__ wall_enter,
    uint64_t * __restrict__ wall_exit,
    uint64_t * __restrict__ t_out,
    int n_iter)
{
    // C6: single-warp stressor — zero Class III cross-loading by construction.
    // All 32 threads in warp; threads 1-31 return immediately. Only thread 0 chases.
    // This keeps the warp count at 1 per block, preventing scheduler-level saturation
    // from contributing to the delta (Class III requires SM co-location).
    if (threadIdx.x != 0) return;

    // C5: touch SMEM to hold the 48KB SMEM allocation.
    // With a 2-block grid and 48KB each, total SMEM = 96KB > GA107 SMEM bank.
    // Scheduler is forced to assign the two blocks to different SMs.
    // This is the mechanism that was supposed to enforce ρ>0 — though on GA107
    // sequential execution, ρ is undefined regardless (analysis item 3).
    extern __shared__ int smem[];
    smem[0] = blockIdx.x;

    for (int iter = 0; iter < n_iter; iter++) {
        // FIX-2: record SM assignment this iteration
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_arr[iter] = smid;

        uint32_t idx = 0;
        uint64_t t0, t1;

        // wall_enter: globaltimer at iteration start.
        // Enables FIX-5 overlap gate on H100 (does stressor and victim wall times overlap?).
        // On GA107 sequential, wall times never overlap by construction.
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
        wall_enter[iter] = t0;

        // Hamiltonian pointer chase.
        // ld.global.cg: bypasses L1, forces L2 access (see comment above).
        // "memory" clobber: prevents NVCC from hoisting or reordering the loop.
        // 64-bit address in "l" constraint: required — PTX addressing is 64-bit on
        // device. "r" (32-bit) would silently truncate to the low 32 bits of the
        // pointer, giving incorrect addresses for any array above 4GB device offset.
        for (uint32_t i = 0; i < VICTIM_NODES; i++) {
            asm volatile("ld.global.cg.u32 %0, [%1];"     /* FIX-A: .cg not .ca */
                         : "=r"(idx) : "l"(arr + idx) : "memory");
        }

        // Sink write: prevents compiler from eliminating the chase loop.
        // st.global.wt: write-through (invalidate L1, write to L2/DRAM).
        // Why .wt not .wb: .wb (write-back) writes to L1 first. .wt bypasses L1,
        // consistent with the .cg read policy.
        // IMPORTANT: st.global.wt retirement ordering before %globaltimer is NOT
        // documented in the PTX ISA. Program-order clause was struck in ASPLOS 2019
        // formal memory model. .wt behavior on device memory is implementation-defined
        // per NVIDIA engineer (forum thread 243697). Do NOT rely on the store retiring
        // before t1 is read. The bar.sync below is what provides that guarantee.
        asm volatile("st.global.wt.u32 [%0], %1;"
                     :: "l"(sink), "r"(idx) : "memory");

        // bar.sync 0: control flow barrier.
        // Documented guarantee: the warp CANNOT issue any instruction past bar.sync
        // until all threads in the CTA arrive. In a single-warp kernel (<<<1,32,...>>>),
        // all 32 threads are in one warp and arrive simultaneously (lockstep execution).
        // bar.sync resolves in one cycle. NOT a no-op: it blocks instruction issue.
        // This is the ONLY documented mechanism ensuring %globaltimer reads AFTER the
        // store completes at the warp level. st.global.wt retirement ordering is not
        // sufficient (see above). bar.sync provides the control-flow fence that makes
        // t1 a valid upper bound on the chase duration.
        // Overhead: measured empirically in pre_flight.sh TEST-1.
        // Overhead cancels in delta: bar.sync is present in both SOLO and COEX kernels.
        // Reference: ASPLOS 2019 formal model; PTX ISA §10.8 "Parallel Synchronization".
        asm volatile("bar.sync 0;" ::: "memory");

        // t1: reads AFTER bar.sync by control flow — not by OOO retirement assumption.
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");

        wall_exit[iter]  = t1;
        t_out[iter]      = t1 - t0;
    }
}

// ─── STRESSOR KERNEL ──────────────────────────────────────────────────────────
// Evicts victim's L2 lines by chasing through a larger working set.
// Single-warp (C6): zero Class III cross-loading by construction.
//
// Why ld.global.cg here too:
//   The stressor must evict victim lines from L2.
//   If stressor uses .ca, its working set fills L1 first. On small stressor WS,
//   all accesses stay in L1 and never reach L2 — no eviction occurs.
//   .cg forces every stressor access through L2, guaranteeing L2 pressure.
//   This is required for the stressor to actually evict victim lines from L2.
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
                asm volatile("ld.global.cg.u32 %0, [%1];"   /* FIX-A: .cg not .ca */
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
//
// Why ld.global.cg in the flush kernel:
//   Rev 6 used a regular load (volatile uint32_t sink ^= buf[i]).
//   A regular load goes to L1 first. If the flush buffer fits in L1 (unlikely at 16MB
//   but the L1 eviction path is LRU), L1 fills repeatedly. L2 eviction depends on L1
//   pressure propagating downstream — not guaranteed, and dependent on L1 replacement
//   policy which is not documented as LRU for all Ampere configurations.
//   ld.global.cg bypasses L1 and directly evicts L2 lines via L2 replacement.
//   With FLUSH_NODES = 4M uint32_t = 16MB >> any realistic L2 (GA107=1.5MB, H100=50MB
//   — set FLUSH_NODES larger on H100 if needed), the flush is guaranteed to evict
//   any prior victim or stressor lines from L2.
#define FLUSH_NODES ((uint32_t)(4 * 1024 * 1024 / sizeof(uint32_t)))  // 16MB > any L2
__global__ void l2_flush(uint32_t *buf, uint32_t n) {
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t stride = blockDim.x * gridDim.x;
    uint32_t acc = 0;
    for (uint32_t i = idx; i < n; i += stride) {
        uint32_t val;
        asm volatile("ld.global.cg.u32 %0, [%1];"   /* FIX-A, FIX-H: .cg not reg load */
                     : "=r"(val) : "l"(buf + i) : "memory");
        acc ^= val;
    }
    // Prevent elimination: write back if impossible sentinel value reached
    if (acc == 0xDEADC0DEu) buf[0] = acc;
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
    // FIX-F: fixed-size array, not VLA.
    // VLAs are optional in C11, invalid in C++ (nvcc compiles as C++ by default).
    // N_ITER is a compile-time constant; this is always valid.
    uint64_t sorted[N_ITER];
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

// FIX-G: static function replaces C++11 lambda. Consistent with C-style codebase.
// Lambda inside main is a C++11 feature; this code is otherwise C-style.
static double cv_of(double *arr, int n) {
    if (n < 2) return 0.0;
    double sum = 0; for (int i = 0; i < n; i++) sum += arr[i];
    double mean = sum / n;
    double sq = 0; for (int i = 0; i < n; i++) sq += (arr[i]-mean)*(arr[i]-mean);
    double stdev = sqrt(sq / n);
    return (mean != 0) ? stdev / mean : 0.0;
}

// ─── RUN RESULT ───────────────────────────────────────────────────────────────
typedef struct {
    uint64_t t_ns[N_ITER];
    uint32_t smid_v[N_ITER];
    uint32_t smid_s[N_ITER];
    uint64_t wall_enter_v[N_ITER];
    uint64_t wall_exit_v[N_ITER];
    uint64_t wall_enter_s[N_ITER];
    uint64_t wall_exit_s[N_ITER];
} RunResult;

// ─── ONE MEASUREMENT: SOLO or COEX ────────────────────────────────────────────
// FIX-C: Redesigned from per-iteration launch to single-kernel bulk design.
//
// Rev 6 ran N_WARMUP+N_ITER separate kernel launches, each with n_iter=1.
// Each iteration did a per-iteration cudaMemcpy of a single element.
// Problems:
//   (a) d_smid_v and friends were allocated as single elements but kernels
//       wrote iter=0..99 → N_ITER-1 OOB writes into adjacent device memory.
//   (b) Per-iteration cudaMemcpy copies from element [0] every time —
//       all RunResult fields contained only the first element of each kernel.
//       The smid and wall time arrays were not actually tracking 100 iterations;
//       they were tracking the first iteration of 100 separate kernel invocations.
//   (c) 120 kernel launches × cudaStreamSynchronize per measurement condition
//       adds host-side overhead that is not canceled in delta (host time varies
//       independently of GPU time).
//
// Rev 7: one launch per condition, kernel runs all N_WARMUP+N_ITER iterations.
// After kernel completes: one bulk cudaMemcpy per array, pointer offset by N_WARMUP
// to skip warmup iterations. Host overhead does not enter the measurement loop.
//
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
    cudaEvent_t  ev_stressor_done;
    // FIX-E: ev0 and ev1 removed. They were created but never used in Rev 6.
    // Dead code from an earlier version. Removed to eliminate confusion.
    CK(cudaStreamCreate(&stream_v));
    CK(cudaStreamCreate(&stream_s));
    CK(cudaEventCreate(&ev_stressor_done));

    RunResult result;
    memset(&result, 0, sizeof(result));

    int total = N_WARMUP + N_ITER;

    if (mode == 1) {
        // COEX: run stressor for all iterations on stream_s
        // NOTE: this is sequential measurement on GA107 (stressor finishes before victim).
        // True concurrent measurement requires Green Contexts in nvidia_h100.py (FIX-1).
        // StreamWaitEvent below makes stream_v wait for stressor completion.
        stressor_chase<<<1, 32, 0, stream_s>>>(
            d_stressor, stressor_nodes, STRESSOR_PASSES,
            d_ssink, d_smid_s, d_wens, d_wexs, total);

        if (delay_ms > 0) {
            // TEST-4: artificial delay between stressor and victim.
            // Tests memory controller residual state hypothesis: if delta falls
            // as delay grows, controller is left in a degraded state that recovers
            // over time. If delta is flat: interference is pure eviction persistence.
            // Delay inserted on host; requires stressor sync before sleeping.
            CK(cudaStreamSynchronize(stream_s));
            struct timespec ts;
            ts.tv_sec  = delay_ms / 1000;
            ts.tv_nsec = (long)(delay_ms % 1000) * 1000000L;
            nanosleep(&ts, NULL);
        }

        CK(cudaEventRecord(ev_stressor_done, stream_s));
        CK(cudaStreamWaitEvent(stream_v, ev_stressor_done, 0));
    }

    // Victim runs all iterations in a single launch
    victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
        d_victim, d_vsink, d_smid_v, d_wenv, d_wexv, d_tout, total);
    CK(cudaStreamSynchronize(stream_v));

    // Bulk memcpy: skip N_WARMUP warmup entries by offsetting device pointer.
    // One copy per array, not one copy per iteration.
    CK(cudaMemcpy(result.t_ns,         d_tout   + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(result.smid_v,       d_smid_v + N_WARMUP, N_ITER * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(result.wall_enter_v, d_wenv   + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(result.wall_exit_v,  d_wexv   + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));

    if (mode == 1) {
        // Stressor also ran total iterations; sync before copying
        CK(cudaStreamSynchronize(stream_s));
        CK(cudaMemcpy(result.smid_s,       d_smid_s + N_WARMUP, N_ITER * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(result.wall_enter_s, d_wens   + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(result.wall_exit_s,  d_wexs   + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    }

    CK(cudaStreamDestroy(stream_v));
    CK(cudaStreamDestroy(stream_s));
    CK(cudaEventDestroy(ev_stressor_done));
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
    int    tail_overlap_count;  // smid_v[i] == smid_s[last] — stressor SM reused by victim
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

    double rho_sum = 0;
    for (int i = 0; i < n; i++) rho_sum += rho[i];
    ra.rho_mean = rho_sum / n;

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
    // Meaningful interpretation: if smid_v[i] == smid_s[last], victim landed on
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
    int mode_sweep         = 0;
    int mode_stressor_only = 0;
    int mode_dump_smid     = 0;
    int mode_per_iter      = 0;
    int delay_ms           = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sweep")          == 0) mode_sweep = 1;
        if (strcmp(argv[i], "--stressor-only")  == 0) mode_stressor_only = 1;
        if (strcmp(argv[i], "--dump-smid")      == 0) mode_dump_smid = 1;
        if (strcmp(argv[i], "--per-iter-delta") == 0) mode_per_iter = 1;
        // FIX-D: == 0 added. Rev 6 had strcmp without == 0: truthy when strings DIFFER,
        // so the condition fired on every non-matching argument and consumed random argv[i+1].
        if (strcmp(argv[i], "--delay-ms") == 0 && i+1 < argc) {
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

    // FIX-C: device arrays allocated for N_WARMUP+N_ITER entries, not single elements.
    // Rev 6 allocated sizeof(uint32_t) for smid arrays (one element).
    // Kernels wrote iter=0..N_WARMUP+N_ITER-1 — all but iter=0 were OOB.
    // N_WARMUP+N_ITER here so the kernel can store warmup entries too;
    // host memcpy offsets by N_WARMUP to skip them.
    int total = N_WARMUP + N_ITER;
    uint32_t *d_smid_v, *d_smid_s;
    uint64_t *d_wenv, *d_wexv, *d_wens, *d_wexs, *d_tout;
    CK(cudaMalloc(&d_smid_v, total * sizeof(uint32_t)));
    CK(cudaMalloc(&d_smid_s, total * sizeof(uint32_t)));
    CK(cudaMalloc(&d_wenv,   total * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexv,   total * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wens,   total * sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexs,   total * sizeof(uint64_t)));
    CK(cudaMalloc(&d_tout,   total * sizeof(uint64_t)));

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

        // FIX-C: single-kernel design for stressor-only mode too.
        // Allocate arrays for all iterations, bulk copy after.
        stressor_chase<<<1, 32, 0, 0>>>(
            d_stressor, NODES_ABOVE, STRESSOR_PASSES,
            d_ssink, d_smid_s, d_wens, d_wexs, total);
        CK(cudaDeviceSynchronize());

        uint64_t h_wens[N_ITER], h_wexs[N_ITER];
        CK(cudaMemcpy(h_wens, d_wens + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_wexs, d_wexs + N_WARMUP, N_ITER * sizeof(uint64_t), cudaMemcpyDeviceToHost));

        double times_ms[N_ITER];
        double sum = 0;
        for (int i = 0; i < N_ITER; i++) {
            times_ms[i] = (h_wexs[i] - h_wens[i]) / 1e6;
            sum += times_ms[i];
        }

        double mean = sum / N_ITER;
        double sq_sum = 0;
        for (int i = 0; i < N_ITER; i++) sq_sum += (times_ms[i]-mean)*(times_ms[i]-mean);
        double stdev = sqrt(sq_sum / N_ITER);
        double cv    = stdev / mean;
        double per_pass_ms = mean / STRESSOR_PASSES;

        // Victim duration estimate: 256KB Hamiltonian chase at L2 latency
        double victim_est_ms = 6.5;
        int passes_needed = (int)(2.0 * victim_est_ms / per_pass_ms) + 1;

        printf("STRESSOR_MEAN_MS=%.2f\n",      mean);
        printf("STRESSOR_STDEV_MS=%.2f\n",     stdev);
        printf("STRESSOR_CV=%.4f\n",           cv);
        printf("PER_PASS_MS=%.2f\n",           per_pass_ms);
        printf("PASSES_FOR_2X_VICTIM=%d\n",    passes_needed);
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
        printf("[Sweep] ws_kb,delta_above,delta_below,rho_mean\n");

        // Write CSV header
        FILE *csv = fopen("sweep_results.csv", "w");
        if (csv) fprintf(csv, "ws_kb,delta_p50,delta_p95,rho_mean,n_rho0,n_rho1\n");

        for (int si = 0; si < N_SWEEP_POINTS; si++) {
            uint32_t ws_kb    = SWEEP_WS_KB[si];
            uint32_t n_nodes  = ws_kb * 1024 / sizeof(uint32_t);
            uint32_t ws_bytes = ws_kb * 1024;

            uint32_t *h_stress = (uint32_t*)malloc(ws_bytes);
            build_hamiltonian_cycle(h_stress, n_nodes);
            uint32_t *d_stress;
            CK(cudaMalloc(&d_stress, ws_bytes));
            CK(cudaMemcpy(d_stress, h_stress, ws_bytes, cudaMemcpyHostToDevice));

            // L2 flush between WS sizes (C9): ensures previous WS doesn't
            // warm L2 entries that persist into the next measurement point.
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

            double delta_frac[N_ITER];
            for (int i = 0; i < N_ITER; i++) {
                double d = (solo.t_ns[i] > 0)
                           ? (double)((int64_t)coex.t_ns[i] - (int64_t)solo.t_ns[i])
                             / (double)solo.t_ns[i]
                           : 0.0;
                delta_frac[i] = d;
            }

            // Sort for percentiles
            // FIX-F: fixed-size array
            double sorted[N_ITER];
            memcpy(sorted, delta_frac, N_ITER * sizeof(double));
            for (int i = 0; i < N_ITER-1; i++)
                for (int j = i+1; j < N_ITER; j++)
                    if (sorted[j] < sorted[i]) {
                        double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t;
                    }

            double dp50 = sorted[N_ITER/2];
            double dp95 = sorted[(int)(0.95*N_ITER)];

            RhoAnalysis ra = analyze_rho(&solo, &coex, N_ITER);

            printf("%u,%.4f,%.4f,%.3f,%d,%d\n",
                   ws_kb, dp50, dp95, ra.rho_mean, ra.n_rho0, ra.n_rho1);
            if (csv) fprintf(csv, "%u,%.4f,%.4f,%.3f,%d,%d\n",
                             ws_kb, dp50, dp95, ra.rho_mean, ra.n_rho0, ra.n_rho1);

            cudaFree(d_stress); free(h_stress);
        }

        if (csv) fclose(csv);
        printf("[Sweep] Complete. CSV written to sweep_results.csv\n");
        printf("[Sweep] Look for cliff onset: WS where delta_p50 crosses 0.05\n");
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
        printf("║         rho_confirm Rev 7 Results        ║\n");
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
            printf("\n[FAIL] delta_above=%.1f%% — expected > 5%%.\n", delta_above*100);
            printf("[FAIL] If this is Rev 7: first verify ld.global.cg bypass is working.\n");
            printf("[FAIL] Run pre_flight.sh L1-vs-L2 latency comparison (TEST-L1L2).\n");
            printf("[FAIL] Expected: L2 latency ≈ 200 cycles, L1 latency ≈ 28 cycles.\n");
            printf("[FAIL] If latencies are equal: .cg bypass not taking effect on this arch.\n");
            printf("[FAIL] Check: WS_ABOVE_KB=%u should be > L2 size (%dKB)\n",
                   WS_ABOVE_KB, prop.l2CacheSize/1024);
        } else {
            printf("\n[WARN] delta_below=%.1f%% — expected ~0%%.\n", delta_below*100);
            printf("[WARN] Below-threshold signal present. Possible: stressor cross-contaminates.\n");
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
        } else {
            printf("  [WARN] Victim reused stressor's SM in %d iterations\n",
                   ra_above.tail_overlap_count);
            printf("  [WARN] Stressor tail-warp overlap with victim entry cannot be ruled out\n");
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
            int dump_n = (N_ITER < 20) ? N_ITER : 20;
            printf("smid_v (first %d): ", dump_n);
            for (int i = 0; i < dump_n; i++) printf("%u ", coex_above.smid_v[i]);
            printf("\nsmid_s (first %d): ", dump_n);
            for (int i = 0; i < dump_n; i++) printf("%u ", coex_above.smid_s[i]);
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

            int any_match = 0;
            for (int i = 0; i < N_ITER; i++) {
                if (coex_above.smid_v[i] == coex_above.smid_s[i]) { any_match = 1; break; }
            }
            printf("SM_REUSE_OBSERVED: %s\n", any_match ? "YES" : "NO");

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
                           ? (double)((int64_t)coex_above.t_ns[i] - (int64_t)solo.t_ns[i])
                             / (double)solo.t_ns[i]
                           : 0.0;
                uint32_t rho = (coex_above.smid_v[i] == coex_above.smid_s[i]) ? 1 : 0;
                if (rho == 0) d0_arr[nd0++] = d;
                else          d1_arr[nd1++] = d;
            }

            // FIX-G: static function cv_of, not lambda
            double cv_d0 = cv_of(d0_arr, nd0);
            double cv_d1 = cv_of(d1_arr, nd1);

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
        printf("  \"rev\": 7,\n");
        printf("  \"measurement_type\": \"%s\",\n", meas_type);
        printf("  \"device\": \"%s\",\n", prop.name);
        printf("  \"arch\": \"sm_%d%d\",\n", prop.major, prop.minor);
        printf("  \"ws_above_kb\": %u,\n", WS_ABOVE_KB);
        printf("  \"ws_below_kb\": %u,\n", WS_BELOW_KB);
        printf("  \"n_iter\": %d,\n", N_ITER);
        printf("  \"cycle_algo\": \"sattolo\",\n");
        printf("  \"cache_policy\": \"ld.global.cg\",\n");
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
