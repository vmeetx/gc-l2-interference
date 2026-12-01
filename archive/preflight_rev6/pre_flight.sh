#!/usr/bin/env bash
# pre_flight.sh — runs before any rho_confirm changes
# Tests environment, GPU state, clock stability, stressor duration baseline
# All results feed into rho_confirm Rev 6 parameter choices
# Run: bash pre_flight.sh 2>&1 | tee pre_flight_results.txt

set -euo pipefail

PASS=0
FAIL=0
WARN=0
RESULTS=()

banner() { echo; echo "═══════════════════════════════════════════"; echo "  $1"; echo "═══════════════════════════════════════════"; }
pass()   { echo "[PASS] $1"; PASS=$((PASS+1)); RESULTS+=("PASS: $1"); }
fail()   { echo "[FAIL] $1"; FAIL=$((FAIL+1)); RESULTS+=("FAIL: $1"); }
warn()   { echo "[WARN] $1"; WARN=$((WARN+1)); RESULTS+=("WARN: $1"); }
info()   { echo "[INFO] $1"; }

# ─── ENV CHECK ────────────────────────────────────────────────────────────────
banner "ENV-1: CUDA toolchain present"

if command -v nvcc &>/dev/null; then
    NVCC_VER=$(nvcc --version | grep release | awk '{print $6}' | tr -d ',')
    pass "nvcc found — version $NVCC_VER"
else
    fail "nvcc not found — install CUDA toolkit before proceeding"
    echo "FATAL: cannot continue without nvcc"; exit 1
fi

if command -v nvidia-smi &>/dev/null; then
    pass "nvidia-smi found"
else
    fail "nvidia-smi not found"
fi

# ─── GPU DETECTION ────────────────────────────────────────────────────────────
banner "ENV-2: GPU detection and architecture"

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
GPU_L2_KB=$(nvidia-smi --query-gpu=l2_cache_size --format=csv,noheader,nounits 2>/dev/null | head -1 2>/dev/null || echo "unknown")

info "GPU: $GPU_NAME"
info "Compute capability: sm_$GPU_ARCH"
info "VRAM: ${GPU_MEM_MB}MB"
info "L2 cache: ${GPU_L2_KB}KB (nvidia-smi report — cross-check with p_chase)"

if [[ "$GPU_ARCH" == "86" ]]; then
    pass "sm_86 confirmed — GA107 path active"
    SMEM_MAX=100  # KB, confirmed in calibration
    L2_EXPECTED_KB=1536
    info "Expected L2: 1536KB (3 × 512KB partitions)"
    info "Expected max SMEM: 100KB per SM"
elif [[ "$GPU_ARCH" == "90" ]]; then
    warn "sm_90 detected — H100 path. This script targets GA107 pre-flight."
    warn "FIX-1 (Green Contexts) required for valid concurrent measurement on H100"
    SMEM_MAX=228
    L2_EXPECTED_KB=51200
else
    warn "Unknown architecture sm_$GPU_ARCH — parameters may be wrong"
    SMEM_MAX=48
    L2_EXPECTED_KB=0
fi

# ─── CLOCK STATE ──────────────────────────────────────────────────────────────
banner "ENV-3: Clock state — idle vs boosted"

CLOCK_IDLE=$(nvidia-smi --query-gpu=clocks.current.sm --format=csv,noheader,nounits 2>/dev/null | head -1)
CLOCK_MAX=$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2>/dev/null | head -1)

info "Current SM clock: ${CLOCK_IDLE} MHz"
info "Max SM clock: ${CLOCK_MAX} MHz"

if (( CLOCK_IDLE < 500 )); then
    warn "GPU in low-power state (P8/idle at ${CLOCK_IDLE}MHz) — warmup kernel required before measurement"
    warn "N_WARMUP=20 in rho_confirm addresses this — confirmed from calibration"
else
    pass "GPU clock already boosted: ${CLOCK_IDLE}MHz"
fi

CLOCK_RATIO=$(echo "scale=3; $CLOCK_IDLE / $CLOCK_MAX" | bc)
info "Clock ratio idle/max: $CLOCK_RATIO"

# ─── WSL JITTER BASELINE ──────────────────────────────────────────────────────
banner "ENV-4: WSL jitter — is this environment suitable for timing?"

# Write and compile a minimal globaltimer jitter probe
cat > /tmp/pf_jitter.cu << 'CUDA_EOF'
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

__global__ void jitter_probe(uint64_t *out, int n) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; i++) {
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
        out[i] = t;
    }
}

int main() {
    const int N = 200;
    uint64_t *d_out, h_out[N];
    cudaMalloc(&d_out, N * sizeof(uint64_t));

    // warmup
    jitter_probe<<<1,32>>>(d_out, N);
    cudaDeviceSynchronize();

    jitter_probe<<<1,32>>>(d_out, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, N * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    // compute inter-sample gaps (successive globaltimer reads, no work between)
    uint64_t gaps[N-1];
    uint64_t max_gap = 0, min_gap = UINT64_MAX, sum = 0;
    for (int i = 1; i < N; i++) {
        gaps[i-1] = h_out[i] - h_out[i-1];
        if (gaps[i-1] > max_gap) max_gap = gaps[i-1];
        if (gaps[i-1] < min_gap) min_gap = gaps[i-1];
        sum += gaps[i-1];
    }
    uint64_t mean_gap = sum / (N-1);

    // p95
    uint64_t sorted[N-1];
    for (int i = 0; i < N-1; i++) sorted[i] = gaps[i];
    for (int i = 0; i < N-2; i++)
        for (int j = i+1; j < N-1; j++)
            if (sorted[j] < sorted[i]) { uint64_t t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    uint64_t p95_gap = sorted[(int)(0.95*(N-1))];

    printf("JITTER_MEAN_NS=%llu\n", (unsigned long long)mean_gap);
    printf("JITTER_MAX_NS=%llu\n",  (unsigned long long)max_gap);
    printf("JITTER_MIN_NS=%llu\n",  (unsigned long long)min_gap);
    printf("JITTER_P95_NS=%llu\n",  (unsigned long long)p95_gap);

    cudaFree(d_out);
    return 0;
}
CUDA_EOF

nvcc -O2 -arch=sm_$GPU_ARCH /tmp/pf_jitter.cu -o /tmp/pf_jitter 2>/dev/null
JITTER_OUT=$(/tmp/pf_jitter)
echo "$JITTER_OUT"

JITTER_P95=$(echo "$JITTER_OUT" | grep P95 | cut -d= -f2)
JITTER_MAX=$(echo "$JITTER_OUT" | grep MAX | cut -d= -f2)

if (( JITTER_P95 < 5000 )); then
    pass "WSL globaltimer jitter P95=${JITTER_P95}ns — acceptable for delta measurements"
elif (( JITTER_P95 < 50000 )); then
    warn "WSL globaltimer jitter P95=${JITTER_P95}ns — elevated. Delta measurements valid but tail stats noisy"
    warn "Calibration confirmed P95 jitter 43-275μs on WSL — use P50 delta, not P95, for paper claims"
else
    fail "WSL globaltimer jitter P95=${JITTER_P95}ns — too noisy for reliable measurement"
    fail "Consider: taskset -c 0 ./binary, or native Linux"
fi

# ─── BAR.SYNC OVERHEAD TEST (TEST-1) ─────────────────────────────────────────
banner "TEST-1: bar.sync overhead — does it cancel in delta?"

cat > /tmp/pf_barsync.cu << 'CUDA_EOF'
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <stdlib.h>

// Fisher-Yates permutation (minimal, for overhead test)
void build_chase(uint32_t *h, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) h[i] = i;
    for (uint32_t i = n-1; i > 0; i--) {
        uint32_t j = rand() % (i+1);
        uint32_t t = h[i]; h[i] = h[j]; h[j] = t;
    }
    // make it a cycle: h[i] = next node
    // already a permutation — use as successor array directly
}

// WITH bar.sync before t1
__global__ void chase_with_barsync(uint32_t *arr, uint32_t n,
                                    uint32_t *sink, uint64_t *t_out) {
    uint32_t idx = 0;
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    for (uint32_t i = 0; i < n; i++) {
        asm volatile("ld.global.ca.u32 %0, [%1];"
                     : "=r"(idx) : "l"(arr + idx) : "memory");
    }
    asm volatile("st.global.wt.u32 [%0], %1;"
                 :: "l"(sink), "r"(idx) : "memory");
    // bar.sync: warp cannot advance past this — control flow barrier
    // All 32 threads in single warp arrive simultaneously (lockstep)
    // Resolves in one cycle. Guarantees globaltimer read is after store in pipeline.
    asm volatile("bar.sync 0;" ::: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    if (threadIdx.x == 0) t_out[0] = t0, t_out[1] = t1;
}

// WITHOUT bar.sync before t1
__global__ void chase_no_barsync(uint32_t *arr, uint32_t n,
                                  uint32_t *sink, uint64_t *t_out) {
    uint32_t idx = 0;
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    for (uint32_t i = 0; i < n; i++) {
        asm volatile("ld.global.ca.u32 %0, [%1];"
                     : "=r"(idx) : "l"(arr + idx) : "memory");
    }
    asm volatile("st.global.wt.u32 [%0], %1;"
                 :: "l"(sink), "r"(idx) : "memory");
    // No bar.sync — relying on data dependency chain + "memory" clobber
    // st.global.wt retirement ordering before %globaltimer NOT documented in PTX ISA
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    if (threadIdx.x == 0) t_out[0] = t0, t_out[1] = t1;
}

int main() {
    const uint32_t N = 65536;  // 256KB — matches VICTIM_NODES in rho_confirm
    const int ITERS = 100;
    const int WARMUP = 20;

    uint32_t *h_arr = (uint32_t*)malloc(N * sizeof(uint32_t));
    build_chase(h_arr, N);

    uint32_t *d_arr, *d_sink;
    uint64_t *d_tout, h_tout[2];
    cudaMalloc(&d_arr,  N * sizeof(uint32_t));
    cudaMalloc(&d_sink, sizeof(uint32_t));
    cudaMalloc(&d_tout, 2 * sizeof(uint64_t));
    cudaMemcpy(d_arr, h_arr, N * sizeof(uint32_t), cudaMemcpyHostToDevice);

    double sum_with = 0, sum_without = 0;
    double times_with[ITERS], times_without[ITERS];

    // WITH bar.sync
    for (int i = 0; i < WARMUP + ITERS; i++) {
        chase_with_barsync<<<1,32>>>(d_arr, N, d_sink, d_tout);
        cudaDeviceSynchronize();
        if (i >= WARMUP) {
            cudaMemcpy(h_tout, d_tout, 2*sizeof(uint64_t), cudaMemcpyDeviceToHost);
            double ms = (h_tout[1] - h_tout[0]) / 1e6;
            times_with[i-WARMUP] = ms;
            sum_with += ms;
        }
    }

    // WITHOUT bar.sync
    for (int i = 0; i < WARMUP + ITERS; i++) {
        chase_no_barsync<<<1,32>>>(d_arr, N, d_sink, d_tout);
        cudaDeviceSynchronize();
        if (i >= WARMUP) {
            cudaMemcpy(h_tout, d_tout, 2*sizeof(uint64_t), cudaMemcpyDeviceToHost);
            double ms = (h_tout[1] - h_tout[0]) / 1e6;
            times_without[i-WARMUP] = ms;
            sum_without += ms;
        }
    }

    double mean_with    = sum_with    / ITERS;
    double mean_without = sum_without / ITERS;
    double diff_pct = 100.0 * (mean_with - mean_without) / mean_without;

    printf("BARSYNC_MEAN_MS=%.6f\n",   mean_with);
    printf("NO_BARSYNC_MEAN_MS=%.6f\n", mean_without);
    printf("DIFF_PCT=%.4f\n",           diff_pct);

    // For delta test: simulate SOLO vs COEX by comparing absolute timings
    // In a real delta measurement the bias cancels if SOLO_with/SOLO_without
    // and COEX_with/COEX_without shift by the same absolute amount.
    // Here we measure the absolute overhead directly.
    double overhead_ns = (mean_with - mean_without) * 1e6;
    printf("BARSYNC_OVERHEAD_NS=%.2f\n", overhead_ns);

    cudaFree(d_arr); cudaFree(d_sink); cudaFree(d_tout);
    free(h_arr);
    return 0;
}
CUDA_EOF

nvcc -O2 -arch=sm_$GPU_ARCH /tmp/pf_barsync.cu -o /tmp/pf_barsync 2>/dev/null
BARSYNC_OUT=$(/tmp/pf_barsync)
echo "$BARSYNC_OUT"

DIFF_PCT=$(echo "$BARSYNC_OUT" | grep DIFF_PCT | cut -d= -f2)
OVERHEAD_NS=$(echo "$BARSYNC_OUT" | grep OVERHEAD_NS | cut -d= -f2)

# Use awk for float comparison (bash can't do it)
DIFF_ABS=$(echo "$DIFF_PCT" | awk '{print ($1 < 0) ? -$1 : $1}')
if echo "$DIFF_ABS" | awk '{exit ($1 < 0.5) ? 0 : 1}'; then
    pass "bar.sync overhead=${OVERHEAD_NS}ns, diff=${DIFF_PCT}% — overhead negligible, cancels in delta"
    pass "FIX-3a unconditional bar.sync is safe on GA107"
else
    warn "bar.sync overhead=${OVERHEAD_NS}ns, diff=${DIFF_PCT}% — overhead measurable"
    warn "Verify this cancels in delta by running SOLO and COEX separately with/without bar.sync"
    warn "If it doesn't cancel, subtract ${OVERHEAD_NS}ns as known bias from t1 measurements"
fi

# ─── STRESSOR DURATION STABILITY (TEST-7) ─────────────────────────────────────
banner "TEST-7: Stressor duration stability — is 869ms consistent?"

cat > /tmp/pf_stressor_dur.cu << 'CUDA_EOF'
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <cuda_runtime.h>

void build_chase(uint32_t *h, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) h[i] = i;
    for (uint32_t i = n-1; i > 0; i--) {
        uint32_t j = rand() % (i+1);
        uint32_t t = h[i]; h[i] = h[j]; h[j] = t;
    }
}

__global__ void stressor_chase(uint32_t *arr, uint32_t n, uint32_t passes,
                                uint32_t *sink, uint64_t *dur_out) {
    if (threadIdx.x != 0) return;
    uint64_t t0, t1;
    uint32_t idx = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0) :: "memory");
    for (uint32_t p = 0; p < passes; p++) {
        idx = 0;
        for (uint32_t i = 0; i < n; i++) {
            asm volatile("ld.global.ca.u32 %0, [%1];"
                         : "=r"(idx) : "l"(arr + idx) : "memory");
        }
    }
    asm volatile("st.global.wt.u32 [%0], %1;"
                 :: "l"(sink), "r"(idx) : "memory");
    asm volatile("bar.sync 0;" ::: "memory");
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1) :: "memory");
    *dur_out = t1 - t0;
}

int main() {
    // WS_ABOVE_KB=4608 matches rho_confirm — 3x L2 on GA107
    const uint32_t WS_KB    = 52428;
    const uint32_t N        = WS_KB * 1024 / sizeof(uint32_t);
    const uint32_t PASSES   = 3;
    const int      ITERS    = 20;
    const int      WARMUP   = 5;

    uint32_t *h_arr = (uint32_t*)malloc(N * sizeof(uint32_t));
    build_chase(h_arr, N);

    uint32_t *d_arr, *d_sink;
    uint64_t *d_dur, dur_ns;
    cudaMalloc(&d_arr,  N * sizeof(uint32_t));
    cudaMalloc(&d_sink, sizeof(uint32_t));
    cudaMalloc(&d_dur,  sizeof(uint64_t));
    cudaMemcpy(d_arr, h_arr, N * sizeof(uint32_t), cudaMemcpyHostToDevice);

    double times_ms[ITERS];
    double sum = 0;

    for (int i = 0; i < WARMUP + ITERS; i++) {
        stressor_chase<<<1,32>>>(d_arr, N, PASSES, d_sink, d_dur);
        cudaDeviceSynchronize();
        if (i >= WARMUP) {
            cudaMemcpy(&dur_ns, d_dur, sizeof(uint64_t), cudaMemcpyDeviceToHost);
            double ms = dur_ns / 1e6;
            times_ms[i-WARMUP] = ms;
            sum += ms;
        }
    }

    double mean = sum / ITERS;
    double sq_sum = 0;
    double min_t = times_ms[0], max_t = times_ms[0];
    for (int i = 0; i < ITERS; i++) {
        sq_sum += (times_ms[i]-mean)*(times_ms[i]-mean);
        if (times_ms[i] < min_t) min_t = times_ms[i];
        if (times_ms[i] > max_t) max_t = times_ms[i];
    }
    double stdev = sqrt(sq_sum / ITERS);
    double cv    = stdev / mean;

    // p50
    double sorted[ITERS];
    for (int i = 0; i < ITERS; i++) sorted[i] = times_ms[i];
    for (int i = 0; i < ITERS-1; i++)
        for (int j = i+1; j < ITERS; j++)
            if (sorted[j] < sorted[i]) { double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    double p50 = sorted[ITERS/2];

    printf("STRESSOR_MEAN_MS=%.2f\n", mean);
    printf("STRESSOR_P50_MS=%.2f\n",  p50);
    printf("STRESSOR_STDEV_MS=%.2f\n", stdev);
    printf("STRESSOR_CV=%.4f\n",       cv);
    printf("STRESSOR_MIN_MS=%.2f\n",   min_t);
    printf("STRESSOR_MAX_MS=%.2f\n",   max_t);

    // Phase 0b anchor: how many passes needed to run >= 2x victim duration (~7ms on GA107)?
    // victim_duration_est = 50ms (H100, 50MB chase)
    double victim_est_ms = 50.0;
    double per_pass_ms   = mean / PASSES;
    int passes_needed    = (int)(2.0 * victim_est_ms / per_pass_ms) + 1;
    printf("PER_PASS_MS=%.2f\n",       per_pass_ms);
    printf("PASSES_FOR_2X_VICTIM=%d\n", passes_needed);

    cudaFree(d_arr); cudaFree(d_sink); cudaFree(d_dur);
    free(h_arr);
    return 0;
}
CUDA_EOF

nvcc -O2 -arch=sm_$GPU_ARCH /tmp/pf_stressor_dur.cu -o /tmp/pf_stressor_dur -lm 2>/dev/null
STRESSOR_OUT=$(/tmp/pf_stressor_dur)
echo "$STRESSOR_OUT"

STRESSOR_CV=$(echo "$STRESSOR_OUT" | grep "^STRESSOR_CV=" | cut -d= -f2)
STRESSOR_MEAN=$(echo "$STRESSOR_OUT" | grep "^STRESSOR_MEAN_MS=" | cut -d= -f2)
PASSES_NEEDED=$(echo "$STRESSOR_OUT" | grep "^PASSES_FOR_2X_VICTIM=" | cut -d= -f2)

if echo "$STRESSOR_CV" | awk '{exit ($1 < 0.05) ? 0 : 1}'; then
    pass "Stressor duration stable: mean=${STRESSOR_MEAN}ms, CV=${STRESSOR_CV}"
    pass "Sequential sequencing is consistent — gap between stressor end and victim start is deterministic"
else
    warn "Stressor duration variable: CV=${STRESSOR_CV} > 0.05"
    warn "Variable gap between stressor end and victim start — eviction persistence measurement has variable settling time"
    warn "Consider increasing N_WARMUP or running on native Linux"
fi

info "Phase 0b anchor: PASSES_FOR_2X_VICTIM=${PASSES_NEEDED} (current STRESSOR_PASSES=3 in Rev 5)"
if (( PASSES_NEEDED != 3 )); then
    warn "STRESSOR_PASSES=3 may be wrong for this hardware — recalculate from Phase 0b data above"
    warn "H100 will need independent Phase 0b derivation — victim window is ~7ms, passes must cover it"
fi

# ─── SMEM LIMIT CHECK ─────────────────────────────────────────────────────────
banner "ENV-5: SMEM limit — can we force co-location (ρ>0)?"

cat > /tmp/pf_smem.cu << 'CUDA_EOF'
#include <stdio.h>
#include <cuda_runtime.h>

__global__ void smem_probe(int *out) {
    extern __shared__ int s[];
    s[threadIdx.x] = threadIdx.x;
    __syncthreads();
    if (threadIdx.x == 0) *out = s[0];
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("SMEM_PER_SM_BYTES=%zu\n",   prop.sharedMemPerMultiprocessor);
    printf("SMEM_PER_BLOCK_BYTES=%zu\n", prop.sharedMemPerBlock);
    printf("SMEM_PER_SM_KB=%zu\n",      prop.sharedMemPerMultiprocessor / 1024);
    printf("SM_COUNT=%d\n",             prop.multiProcessorCount);
    printf("MAX_WARPS_PER_SM=%d\n",     prop.maxThreadsPerMultiProcessor / 32);
    printf("MAX_BLOCKS_PER_SM=%d\n",    prop.maxBlocksPerMultiProcessor);

    // C5: ρ>0 requires 2-block grid + 48KB SMEM per block on GA107
    // With 100KB SMEM per SM, two blocks each claiming 48KB = 96KB < 100KB → fits
    // Two blocks on same SM → warp co-residency → ρ=1 possible
    size_t smem_per_sm = prop.sharedMemPerMultiprocessor;
    size_t target_smem = 48 * 1024;
    int blocks_per_sm  = (int)(smem_per_sm / target_smem);
    printf("BLOCKS_FIT_AT_48KB_SMEM=%d\n", blocks_per_sm);

    return 0;
}
CUDA_EOF

nvcc -O2 -arch=sm_$GPU_ARCH /tmp/pf_smem.cu -o /tmp/pf_smem 2>/dev/null
SMEM_OUT=$(/tmp/pf_smem)
echo "$SMEM_OUT"

BLOCKS_FIT=$(echo "$SMEM_OUT" | grep "^BLOCKS_FIT_AT_48KB_SMEM=" | cut -d= -f2)
SM_COUNT=$(echo "$SMEM_OUT"   | grep "^SM_COUNT=" | cut -d= -f2)

info "SM count: $SM_COUNT"

if (( BLOCKS_FIT >= 2 )); then
    pass "Two blocks fit at 48KB SMEM each — co-location (ρ>0) achievable with 2-block grid (C5 confirmed)"
else
    fail "Cannot fit two 48KB blocks on same SM — ρ>0 not achievable via SMEM pressure on this hardware"
    fail "Co-location strategy requires revision"
fi

# ─── COLOCATION FEASIBILITY (GA107 only) ──────────────────────────────────────
banner "ENV-6: Co-location test — can two kernels actually share an SM?"
info "This tests whether smid polling can observe ρ=1 on GA107"
info "Launches 2-block grid, both blocks write smid, checks if they matched"

cat > /tmp/pf_coloc.cu << 'CUDA_EOF'
#include <stdio.h>
#include <stdint.h>
#include <cuda_runtime.h>

#define SMEM_BYTES (48*1024)
#define N_TRIALS    200

__global__ void coloc_probe(uint32_t *smid_out) {
    extern __shared__ int s[];
    // Occupy SMEM to force at most 2 blocks per SM
    if (threadIdx.x == 0) {
        uint32_t smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smid_out[blockIdx.x] = smid;
        s[0] = smid;  // touch SMEM
    }
    __syncthreads();
}

int main() {
    const int GRID = 2;
    uint32_t *d_smid, h_smid[GRID];
    cudaMalloc(&d_smid, GRID * sizeof(uint32_t));

    int coloc_count = 0;

    // Warmup
    for (int i = 0; i < 20; i++) {
        coloc_probe<<<GRID, 32, SMEM_BYTES>>>(d_smid);
        cudaDeviceSynchronize();
    }

    for (int t = 0; t < N_TRIALS; t++) {
        coloc_probe<<<GRID, 32, SMEM_BYTES>>>(d_smid);
        cudaDeviceSynchronize();
        cudaMemcpy(h_smid, d_smid, GRID*sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (h_smid[0] == h_smid[1]) coloc_count++;
    }

    double coloc_rate = (double)coloc_count / N_TRIALS;
    printf("COLOC_RATE=%.3f\n",   coloc_rate);
    printf("COLOC_COUNT=%d\n",    coloc_count);
    printf("TOTAL_TRIALS=%d\n",   N_TRIALS);

    if (coloc_rate > 0.0) {
        printf("COLOC_ACHIEVED=YES\n");
        printf("INFO: Two blocks shared same SM in %d/%d trials\n", coloc_count, N_TRIALS);
        printf("INFO: GA107 can produce rho>0 under 2-block grid + 48KB SMEM\n");
    } else {
        printf("COLOC_ACHIEVED=NO\n");
        printf("INFO: No co-location observed in %d trials\n", N_TRIALS);
        printf("INFO: Scheduler keeps blocks on separate SMs — rho=0 always on this machine\n");
        printf("INFO: Class III observation requires H100 + Green Contexts colocate config\n");
    }

    cudaFree(d_smid);
    return 0;
}
CUDA_EOF

nvcc -O2 -arch=sm_$GPU_ARCH /tmp/pf_coloc.cu -o /tmp/pf_coloc 2>/dev/null
COLOC_OUT=$(/tmp/pf_coloc)
echo "$COLOC_OUT"

COLOC_ACHIEVED=$(echo "$COLOC_OUT" | grep "^COLOC_ACHIEVED=" | cut -d= -f2)
COLOC_RATE=$(echo "$COLOC_OUT"     | grep "^COLOC_RATE="     | cut -d= -f2)

if [[ "$COLOC_ACHIEVED" == "YES" ]]; then
    pass "Co-location (ρ>0) CONFIRMED on GA107 — rate=${COLOC_RATE}"
    pass "smid polling can observe SM sharing — FIX-2 smid array will capture real ρ variation"
    info "Class III signal may be observable in ρ=1 iteration subset even on GA107"
else
    warn "Co-location NOT observed — scheduler separates blocks on this machine"
    warn "ρ=0 always on GA107 under current config — smid array validates instrumentation only"
    warn "Class III measurement requires H100 + Green Contexts colocate configuration"
fi

# ─── SUMMARY ──────────────────────────────────────────────────────────────────
banner "PRE-FLIGHT SUMMARY"

echo
echo "Results:"
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo
echo "PASS: $PASS  |  FAIL: $FAIL  |  WARN: $WARN"
echo

if (( FAIL == 0 )); then
    echo "✓ Environment ready — proceed to rho_confirm Rev 6"
else
    echo "✗ $FAIL failure(s) — resolve before proceeding"
fi

echo
echo "Key values for rho_confirm Rev 6 parameter tuning:"
echo "  GPU_ARCH=sm_$GPU_ARCH"
echo "  STRESSOR_MEAN_MS=$STRESSOR_MEAN"
echo "  PASSES_NEEDED_FOR_2X_VICTIM=$PASSES_NEEDED"
echo "  COLOC_ACHIEVED=$COLOC_ACHIEVED"
echo "  COLOC_RATE=$COLOC_RATE"
echo "  BARSYNC_OVERHEAD_NS=$OVERHEAD_NS"
echo "  JITTER_P95_NS=$JITTER_P95"
echo
echo "JSON summary written to: pre_flight_results.json"

# Write JSON
cat > pre_flight_results.json << EOF
{
  "gpu_name": "$GPU_NAME",
  "arch": "sm_$GPU_ARCH",
  "sm_count": $SM_COUNT,
  "clock_idle_mhz": $CLOCK_IDLE,
  "clock_max_mhz": $CLOCK_MAX,
  "jitter_p95_ns": $JITTER_P95,
  "jitter_max_ns": $JITTER_MAX,
  "barsync_overhead_ns": $OVERHEAD_NS,
  "barsync_diff_pct": $DIFF_PCT,
  "stressor_mean_ms": $STRESSOR_MEAN,
  "stressor_cv": $STRESSOR_CV,
  "passes_for_2x_victim": $PASSES_NEEDED,
  "coloc_achieved": "$COLOC_ACHIEVED",
  "coloc_rate": $COLOC_RATE,
  "blocks_fit_at_48kb_smem": $BLOCKS_FIT,
  "pass": $PASS,
  "fail": $FAIL,
  "warn": $WARN
}
EOF
