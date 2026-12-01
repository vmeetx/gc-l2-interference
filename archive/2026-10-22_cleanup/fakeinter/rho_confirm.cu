// rho_confirm.cu — Build 2 Rev 5
//
// PURPOSE: Confirm three facts before tier-2 production pairs on H100.
//   (1) delta_above > 0  — instrument detects interference when stressor WS > L2
//   (2) delta_below ≈ 0  — instrument reads zero when stressor WS < L2
//   (3) rho readable     — smid PTX works, co-location measurable
//
// COMPILER ELIMINATION BUG (Rev 4 failure):
//   The Hamiltonian chase loop computes idx that returns to 0 after VICTIM_NODES steps.
//   Compiler proved idx=0 at loop exit, eliminated entire loop body.
//   SASS showed zero LDG instructions — confirmed complete elimination.
//   Fix: idx written to *sink (global memory) via st.global.wt BEFORE t1 is read.
//   st.global.wt: write-through, bypasses L2 — does not pollute victim's L2 lines.
//   Compiler cannot prove sink is dead → cannot eliminate loop that produces idx.
//
// VICTIM DESIGN:
//   256KB Hamiltonian pointer chase (65536 × uint32_t).
//   Why 256KB: 32KB below PLRU onset (288KB/partition). Fits in one 512KB partition.
//   Gets reliable L2 hits when warm. After 4608KB stressor, all partition lines evicted.
//   Why pointer chase not linear scan: dependent loads defeat hardware prefetcher.
//   Each address = previous load value → serial dependency → pure latency signal.
//   Why warm SOLO baseline: production decode cache is warm between iterations.
//   Artificially cold SOLO (memset) measures a scenario that doesn't exist in production.
//
// STRESSOR DESIGN:
//   WS_ABOVE=4608KB = 3× L2 total → pigeonhole guarantees full eviction of all 3 partitions.
//   WS_BELOW=64KB = 1/8 of one partition → victim lines survive in remaining partition space.
//   3 passes per stressor call: pass 1 evicts L2, passes 2-3 guarantee no residual lines.
//   mclk instability (CV~1.0): affects stressor wall time, NOT eviction completeness.
//   4608KB of accesses happen regardless of clock speed. Stream dependency ensures
//   victim never starts before stressor finishes.
//
// TIMING:
//   ev0 placed AFTER cudaStreamWaitEvent, BEFORE victim kernel.
//   elapsed(ev0→ev1) = pure victim kernel time.
//   ev0 before StreamWaitEvent (Rev 1/2 bug) = stressor time + victim time → invalid.
//
// SMEM:
//   48KB per kernel. 2×48KB=96KB < 100KB per SM → co-location eligible.
//   Required for future Class III measurement. No functional role in Class I.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", \
                cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// ── constants ─────────────────────────────────────────────────────────────
#define VICTIM_NODES   65536u                              // 256KB
#define VICTIM_BYTES   (VICTIM_NODES * sizeof(uint32_t))

#define WS_ABOVE_KB    4608
#define WS_BELOW_KB    64
#define NODES_ABOVE    ((uint32_t)(WS_ABOVE_KB * 1024 / sizeof(uint32_t)))
#define NODES_BELOW    ((uint32_t)(WS_BELOW_KB  * 1024 / sizeof(uint32_t)))

#define STRESSOR_PASSES  3   // 1 pass evicts L2; 3 passes = no residual ambiguity
#define N_WARMUP         20  // warm clocks to 1492MHz + warm victim data into L2
#define N_ITER           100
#define SMEM_BYTES       (48 * 1024)
#define CV_WARN          0.15

// ── Hamiltonian successor cycle ───────────────────────────────────────────
// Fisher-Yates → successor array wired as a single cycle visiting all n nodes.
// Proven unbiased on this platform (RAND_MAX=2147483647, n < 2^31).
static void build_successor_cycle(uint32_t *arr, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) arr[i] = i;
    srand(42);
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)((double)rand() /
                     ((double)RAND_MAX + 1.0) * (i + 1));
        uint32_t tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
    }
    uint32_t *succ = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (uint32_t i = 0; i < n - 1; i++) succ[arr[i]] = arr[i + 1];
    succ[arr[n - 1]] = arr[0];
    memcpy(arr, succ, n * sizeof(uint32_t));
    free(succ);
}

// ── kernels ───────────────────────────────────────────────────────────────

// victim_chase: 256KB Hamiltonian pointer chase, single warp, thread 0 only.
//
// SINK PARAMETER: idx after VICTIM_NODES steps returns to 0 (Hamiltonian cycle
// property). Compiler proved this at compile time in Rev 4 and eliminated the
// entire loop — SASS showed 0 LDG instructions. Fix: write idx to *sink via
// st.global.wt before reading t1. st.global.wt bypasses L2 on write path so
// this store does not evict victim's own lines or pollute L2 state.
// Compiler cannot prove *sink is unreachable → cannot eliminate loop.
__global__ void victim_chase(
    const uint32_t * __restrict__ chase,
    uint32_t  n_nodes,
    int       n_passes,
    int      *smid_out,
    uint64_t *wall_enter_out,
    uint64_t *wall_exit_out,
    uint32_t *sink)              // escape point for idx — prevents loop elimination
{
    extern __shared__ float smem[];   // 48KB — forces SMEM reservation for co-location
    if (threadIdx.x != 0) return;

    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    *smid_out       = smid;
    *wall_enter_out = t0;

    uint32_t idx = 0;
    for (int p = 0; p < n_passes; p++)
        for (uint32_t s = 0; s < n_nodes; s++)
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(idx) : "l"(chase + idx) : "memory");

    // Write idx to global memory BEFORE reading t1.
    // st.global.wt = write-through: bypasses L2, goes directly to DRAM write buffer.
    // Does NOT evict victim's read lines from L2 — L2 read and write paths are separate.
    // This is the loop escape. Without it: loop eliminated. With it: loop must execute.
    asm volatile("st.global.wt.u32 [%0], %1;"
                 :: "l"(sink), "r"(idx) : "memory");

    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    *wall_exit_out = t1;
}

// stressor_chase: same structure as victim, variable working set.
// Sink parameter for same reason — compiler will eliminate stressor loop too
// if idx has no observable escape to global memory.
__global__ void stressor_chase(
    const uint32_t * __restrict__ chase,
    uint32_t  n_nodes,
    int       n_passes,
    int      *smid_out,
    uint64_t *wall_enter_out,
    uint64_t *wall_exit_out,
    uint32_t *sink)
{
    if (threadIdx.x != 0) return;

    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    *smid_out       = smid;
    *wall_enter_out = t0;

    uint32_t idx = 0;
    for (int p = 0; p < n_passes; p++)
        for (uint32_t s = 0; s < n_nodes; s++)
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(idx) : "l"(chase + idx) : "memory");

    asm volatile("st.global.wt.u32 [%0], %1;"
                 :: "l"(sink), "r"(idx) : "memory");

    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    *wall_exit_out = t1;
}

// ── statistics ────────────────────────────────────────────────────────────
static int cmp_double(const void *a, const void *b) {
    double da = *(double *)a, db = *(double *)b;
    return (da > db) - (da < db);
}
static double p50(double *arr, int n) {
    double *tmp = (double *)malloc(n * sizeof(double));
    memcpy(tmp, arr, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_double);
    double v = tmp[n / 2];
    free(tmp);
    return v;
}
static double cv(double *arr, int n) {
    double s = 0, s2 = 0;
    for (int i = 0; i < n; i++) { s += arr[i]; s2 += arr[i] * arr[i]; }
    double mean = s / n;
    double var  = s2 / n - mean * mean;
    return (mean > 0 && var > 0) ? sqrt(var) / mean : 0.0;
}

// ── main ──────────────────────────────────────────────────────────────────
int main(void) {
    fprintf(stderr, "[rho_confirm Rev 5] Build 2 — confirmation tier\n");
    fprintf(stderr, "Victim: pointer chase 256KB (%u nodes)\n", VICTIM_NODES);
    fprintf(stderr, "Stressor above: %dKB  below: %dKB  passes: %d\n",
            WS_ABOVE_KB, WS_BELOW_KB, STRESSOR_PASSES);

    // ── allocate chase buffers ────────────────────────────────────────────
    uint32_t *h_victim = (uint32_t *)malloc(VICTIM_BYTES);
    uint32_t *h_above  = (uint32_t *)malloc(NODES_ABOVE * sizeof(uint32_t));
    uint32_t *h_below  = (uint32_t *)malloc(NODES_BELOW * sizeof(uint32_t));
    // Each build_successor_cycle calls srand(42) — same seed, different n,
    // different permutation. Buffers are independent and non-overlapping on device.
    build_successor_cycle(h_victim, VICTIM_NODES);
    build_successor_cycle(h_above,  NODES_ABOVE);
    build_successor_cycle(h_below,  NODES_BELOW);

    uint32_t *d_victim, *d_above, *d_below;
    CK(cudaMalloc(&d_victim, VICTIM_BYTES));
    CK(cudaMalloc(&d_above,  NODES_ABOVE * sizeof(uint32_t)));
    CK(cudaMalloc(&d_below,  NODES_BELOW * sizeof(uint32_t)));
    CK(cudaMemcpy(d_victim, h_victim, VICTIM_BYTES,
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_above,  h_above,  NODES_ABOVE * sizeof(uint32_t),
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_below,  h_below,  NODES_BELOW * sizeof(uint32_t),
                  cudaMemcpyHostToDevice));
    free(h_victim); free(h_above); free(h_below);

    // ── sink buffers ──────────────────────────────────────────────────────
    // One sink per kernel. Value not read back — only purpose is to give the
    // compiler an opaque global memory escape for idx, preventing loop elimination.
    uint32_t *d_sink_v, *d_sink_s;
    CK(cudaMalloc(&d_sink_v, sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink_s, sizeof(uint32_t)));

    // ── measurement outputs ───────────────────────────────────────────────
    int      *d_smid_v,   *d_smid_s;
    uint64_t *d_wenter_v, *d_wexit_v;
    uint64_t *d_wenter_s, *d_wexit_s;
    CK(cudaMalloc(&d_smid_v,   sizeof(int)));
    CK(cudaMalloc(&d_smid_s,   sizeof(int)));
    CK(cudaMalloc(&d_wenter_v, sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexit_v,  sizeof(uint64_t)));
    CK(cudaMalloc(&d_wenter_s, sizeof(uint64_t)));
    CK(cudaMalloc(&d_wexit_s,  sizeof(uint64_t)));

    // ── streams and events ────────────────────────────────────────────────
    cudaStream_t stream_v, stream_s;
    cudaEvent_t  ev0, ev1, ev_stressor_done;
    CK(cudaStreamCreate(&stream_v));
    CK(cudaStreamCreate(&stream_s));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    CK(cudaEventCreate(&ev_stressor_done));

    // Force 48KB SMEM carveout — without this CUDA may silently allocate less,
    // defeating the SM co-location pressure that 2×48KB=96KB is designed to create.
    CK(cudaFuncSetAttribute(victim_chase,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    double *times = (double *)malloc(N_ITER * sizeof(double));

    // ── warmup ───────────────────────────────────────────────────────────
    // Purpose 1: boost SM clock from 210MHz idle to 1492MHz.
    // Purpose 2: warm victim's 256KB lines into L2 so first SOLO measurement
    //            starts from L2-warm state (correct production baseline).
    // Stressor included in warmup to accelerate clock boost (heavier load).
    fprintf(stderr, "Warmup (%d iters)...\n", N_WARMUP);
    for (int i = 0; i < N_WARMUP; i++) {
        victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
            d_victim, VICTIM_NODES, 1,
            d_smid_v, d_wenter_v, d_wexit_v, d_sink_v);
        stressor_chase<<<1, 32, 0, stream_s>>>(
            d_above, NODES_ABOVE, 1,
            d_smid_s, d_wenter_s, d_wexit_s, d_sink_s);
    }
    CK(cudaDeviceSynchronize());
    // Final victim-only pass: last warmup iter ran stressor concurrently which
    // may have evicted victim lines. This restores L2-warm state before measurement.
    victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
        d_victim, VICTIM_NODES, 2,
        d_smid_v, d_wenter_v, d_wexit_v, d_sink_v);
    CK(cudaStreamSynchronize(stream_v));
    fprintf(stderr, "Warmup done.\n");

    // ── phase 0b: stressor timing ─────────────────────────────────────────
    // Measures stressor wall time — not needed for correctness (stream dependency
    // guarantees victim waits) but validates stressor is actually executing.
    // If P50 < 10us, stressor loop was also eliminated → check SASS.
    fprintf(stderr, "\nPhase 0b: stressor timing...\n");
    {
        cudaEvent_t s0, s1;
        CK(cudaEventCreate(&s0));
        CK(cudaEventCreate(&s1));
        double st[30];
        for (int i = 0; i < 30; i++) {
            CK(cudaEventRecord(s0, stream_s));
            stressor_chase<<<1, 32, 0, stream_s>>>(
                d_above, NODES_ABOVE, STRESSOR_PASSES,
                d_smid_s, d_wenter_s, d_wexit_s, d_sink_s);
            CK(cudaEventRecord(s1, stream_s));
            CK(cudaEventSynchronize(s1));
            float ms; CK(cudaEventElapsedTime(&ms, s0, s1));
            st[i] = (double)ms * 1000.0;
        }
        fprintf(stderr, "  stressor P50=%.1fus  CV=%.3f\n", p50(st, 30), cv(st, 30));
        if (p50(st, 30) < 50.0)
            fprintf(stderr, "  CRITICAL: stressor P50 < 50us — loop may be eliminated."
                            " Run: cuobjdump --dump-sass rho_confirm | grep LDG | wc -l\n");
        CK(cudaEventDestroy(s0));
        CK(cudaEventDestroy(s1));
    }

    // ── four conditions ───────────────────────────────────────────────────
    double results[4];
    double cvs[4];
    const char *labels[4]   = {"SOLO above","COEX above","SOLO below","COEX below"};
    uint32_t   *d_chase[4]  = {d_above, d_above, d_below, d_below};
    uint32_t    n_nodes_c[4]= {NODES_ABOVE, NODES_ABOVE, NODES_BELOW, NODES_BELOW};
    int         is_coex[4]  = {0, 1, 0, 1};

    int h_smid_v_last = -1, h_smid_s_last = -1;

    for (int cond = 0; cond < 4; cond++) {
        fprintf(stderr, "\n--- %s ---\n", labels[cond]);

        // Re-warm victim's L2 lines before each condition block.
        // Between blocks the previous block's stressor may have evicted victim lines.
        // 2-pass victim-only launch restores full L2 residency before measurement starts.
        // Within SOLO blocks: each iter re-warms lines for the next (self-warming).
        // Within COEX blocks: each iter intentionally starts cold (stressor evicted).
        // This asymmetry is what we measure.
        victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
            d_victim, VICTIM_NODES, 2,
            d_smid_v, d_wenter_v, d_wexit_v, d_sink_v);
        CK(cudaStreamSynchronize(stream_v));

        for (int it = 0; it < N_ITER; it++) {
            if (!is_coex[cond]) {
                // SOLO: victim runs alone, lines warm from previous iteration.
                // No flush. Warm baseline = correct production model.
                CK(cudaEventRecord(ev0, stream_v));
                victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
                    d_victim, VICTIM_NODES, 1,
                    d_smid_v, d_wenter_v, d_wexit_v, d_sink_v);
                CK(cudaEventRecord(ev1, stream_v));
                CK(cudaEventSynchronize(ev1));

            } else {
                // COEX: stressor evicts L2, then victim runs on evicted cache.
                //
                // Sequence:
                //   stream_s: [stressor] → [ev_stressor_done]
                //   stream_v: .............[StreamWaitEvent] → [ev0] → [victim] → [ev1]
                //
                // ev0 is AFTER StreamWaitEvent — records the moment stream_v unblocks.
                // elapsed(ev0→ev1) = pure victim time on an L2-evicted cache.
                // ev0 before StreamWaitEvent (Rev 1/2) = stressor_time + victim_time.
                stressor_chase<<<1, 32, 0, stream_s>>>(
                    d_chase[cond], n_nodes_c[cond], STRESSOR_PASSES,
                    d_smid_s, d_wenter_s, d_wexit_s, d_sink_s);
                CK(cudaEventRecord(ev_stressor_done, stream_s));
                CK(cudaStreamWaitEvent(stream_v, ev_stressor_done, 0));
                CK(cudaEventRecord(ev0, stream_v));
                victim_chase<<<1, 32, SMEM_BYTES, stream_v>>>(
                    d_victim, VICTIM_NODES, 1,
                    d_smid_v, d_wenter_v, d_wexit_v, d_sink_v);
                CK(cudaEventRecord(ev1, stream_v));
                CK(cudaEventSynchronize(ev1));

                CK(cudaMemcpy(&h_smid_v_last, d_smid_v,
                              sizeof(int), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&h_smid_s_last, d_smid_s,
                              sizeof(int), cudaMemcpyDeviceToHost));
            }

            float ms;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            times[it] = (double)ms * 1000.0;
        }

        results[cond] = p50(times, N_ITER);
        cvs[cond]     = cv(times, N_ITER);
        fprintf(stderr, "  P50=%.2fus  CV=%.3f%s\n",
                results[cond], cvs[cond],
                cvs[cond] > CV_WARN ? "  [mclk instability]" : "");
    }

    // ── rho (single-point from last COEX iteration) ───────────────────────
    // Full rho distribution requires per-iteration smid arrays (Build 5).
    // Expected rho=0 on GA107 with 1-block grids — Class I fires via shared L2
    // regardless of SM co-location.
    fprintf(stderr, "\nLast COEX: victim SM=%d  stressor SM=%d  %s\n",
            h_smid_v_last, h_smid_s_last,
            h_smid_v_last == h_smid_s_last
                ? "co-located=YES (rho>0, Class I + III both possible)"
                : "co-located=NO  (rho=0, pure Class I)");

    // ── results ───────────────────────────────────────────────────────────
    double delta_above = (results[1] - results[0]) / results[0] * 100.0;
    double delta_below = (results[3] - results[2]) / results[2] * 100.0;

    fprintf(stdout, "\n=== rho_confirm Rev 5 Results ===\n");
    fprintf(stdout, "%-16s  P50 = %9.2f us  CV = %.3f\n", "SOLO above",  results[0], cvs[0]);
    fprintf(stdout, "%-16s  P50 = %9.2f us  CV = %.3f\n", "COEX above",  results[1], cvs[1]);
    fprintf(stdout, "delta_above = %+.1f%%\n", delta_above);
    fprintf(stdout, "\n");
    fprintf(stdout, "%-16s  P50 = %9.2f us  CV = %.3f\n", "SOLO below",  results[2], cvs[2]);
    fprintf(stdout, "%-16s  P50 = %9.2f us  CV = %.3f\n", "COEX below",  results[3], cvs[3]);
    fprintf(stdout, "delta_below = %+.1f%%\n", delta_below);
    fprintf(stdout, "\n");

    // Pass criteria:
    // delta_above > +15%: L2→DRAM latency increase detectable.
    //   Floor rationale: L2=207 cycles, DRAM=430 cycles → theoretical delta ~108%.
    //   mclk instability may compress P50 — 15% is conservative minimum.
    //   If below 15%: victim may still not be getting L2 hits. Check SASS for LDGs.
    // delta_below in [-5%, +5%]: instrument reads zero below threshold.
    //   This is the critical false-positive check. A benchmark that fires when
    //   it should not fire is worse than one that doesn't fire at all.
    int pass = 1;
    if (delta_above < 15.0) {
        fprintf(stdout, "FAIL: delta_above=%.1f%% — interference not detected\n",
                delta_above);
        fprintf(stdout, "      Verify LDGs present: "
                        "cuobjdump --dump-sass rho_confirm | grep LDG | wc -l\n");
        pass = 0;
    } else {
        fprintf(stdout, "PASS: delta_above=%.1f%% — Class I interference confirmed\n",
                delta_above);
    }
    if (delta_below < -5.0 || delta_below > 5.0) {
        fprintf(stdout, "FAIL: delta_below=%.1f%% — false positive below threshold\n",
                delta_below);
        pass = 0;
    } else {
        fprintf(stdout, "PASS: delta_below=%.1f%% — instrument reads zero correctly\n",
                delta_below);
    }

    if (pass)
        fprintf(stdout, "\nBuild 2 CONFIRMED. Proceed to tier-2 production pairs on H100.\n");
    else
        fprintf(stdout, "\nBuild 2 FAILED.\n");

    fprintf(stdout,
        "\n{\"build\":2,\"rev\":5,"
        "\"victim\":\"chase_256kb\","
        "\"ws_above_kb\":%d,\"ws_below_kb\":%d,\"stressor_passes\":%d,"
        "\"solo_above_us\":%.2f,\"coex_above_us\":%.2f,\"delta_above_pct\":%.2f,"
        "\"solo_below_us\":%.2f,\"coex_below_us\":%.2f,\"delta_below_pct\":%.2f,"
        "\"cv_solo_above\":%.4f,\"cv_coex_above\":%.4f,"
        "\"cv_solo_below\":%.4f,\"cv_coex_below\":%.4f,"
        "\"smid_victim_last\":%d,\"smid_stressor_last\":%d,\"rho_last\":%d,"
        "\"platform\":\"GA107_validation\","
        "\"mclk_note\":\"bimodal_405_7200MHz_documented\"}\n",
        WS_ABOVE_KB, WS_BELOW_KB, STRESSOR_PASSES,
        results[0], results[1], delta_above,
        results[2], results[3], delta_below,
        cvs[0], cvs[1], cvs[2], cvs[3],
        h_smid_v_last, h_smid_s_last,
        h_smid_v_last == h_smid_s_last ? 1 : 0);

    free(times);
    CK(cudaFree(d_victim)); CK(cudaFree(d_above)); CK(cudaFree(d_below));
    CK(cudaFree(d_sink_v)); CK(cudaFree(d_sink_s));
    CK(cudaFree(d_smid_v)); CK(cudaFree(d_smid_s));
    CK(cudaFree(d_wenter_v)); CK(cudaFree(d_wexit_v));
    CK(cudaFree(d_wenter_s)); CK(cudaFree(d_wexit_s));
    CK(cudaStreamDestroy(stream_v)); CK(cudaStreamDestroy(stream_s));
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaEventDestroy(ev_stressor_done));
    return 0;
}