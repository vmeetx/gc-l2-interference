// =============================================================
// build2_pchase.cu
// L2 boundary sweep + LRU fingerprint
// Compile: nvcc -O3 -arch=sm_86 build2_pchase.cu -o build2_pchase
// =============================================================

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static_assert(sizeof(void*) == 8, "64-bit pointers required");

// -------------------------------------------------------
// CLOCK MEASUREMENT
// -------------------------------------------------------
__global__ void clock_probe_kernel(uint64_t* out) {
    uint64_t acc = threadIdx.x + 1;
    for (int i = 0; i < 1000000; i++) {
        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    out[0] = acc;
}

float measure_gpu_mhz(void) {
    uint64_t* d_out;
    cudaMalloc(&d_out, sizeof(uint64_t));
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    clock_probe_kernel<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    clock_probe_kernel<<<1, 1>>>(d_out);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_out);
    return 1000.0f / ms;
}

// -------------------------------------------------------
// L2 FLUSH KERNEL
// Reads 4MB sequentially — evicts entire 1.5MB L2.
// -------------------------------------------------------
__global__ void l2_flush_kernel(uint32_t* flush_arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    uint32_t acc = 0;
    for (int i = idx; i < n; i += stride) {
        acc += flush_arr[i];
    }
    if (acc == 0xDEADBEEF) flush_arr[0] = acc;
}

void flush_l2(uint32_t* d_flush, int n_flush_elements) {
    l2_flush_kernel<<<128, 256>>>(d_flush, n_flush_elements);
    cudaDeviceSynchronize();
}

// -------------------------------------------------------
// P-CHASE KERNEL
// Single thread. Dependent load chain. ld.global.cg.
// -------------------------------------------------------
__global__ void pchase_kernel(
    uint32_t* __restrict__ arr,
    int       n_iters,
    uint64_t* cycles_out
) {
    uint32_t idx = 0;
    uint32_t next;

    // Warmup: 100 steps, not counted.
    for (int i = 0; i < 100; i++) {
        asm volatile(
            "ld.global.cg.u32 %0, [%1];"
            : "=r"(next)
            : "l"((unsigned long long)(arr + idx))
        );
        idx = next;
    }

    asm volatile("" ::: "memory");
    uint64_t start = clock64();
    asm volatile("" ::: "memory");

    for (int i = 0; i < n_iters; i++) {
        asm volatile(
            "ld.global.cg.u32 %0, [%1];"
            : "=r"(next)
            : "l"((unsigned long long)(arr + idx))
        );
        idx = next;
    }

    asm volatile("" ::: "memory");
    uint64_t end = clock64();
    asm volatile("" ::: "memory");

    // Write idx — prevents compiler eliminating the loop.
    cycles_out[0] = end - start;
    cycles_out[1] = (uint64_t)idx;
}

// -------------------------------------------------------
// LRU FINGERPRINT — split across two kernel launches.
// L1 is flushed at kernel boundaries on Ampere.
// Kernel 1: fill partition + MRU-protect index 0 + overflow.
// Kernel 2: probe index 0 with clean L1 — hits L2 only.
// -------------------------------------------------------
__global__ void lru_fill_kernel(
    uint32_t* fill_arr,
    uint32_t* overflow_arr,
    uint64_t* result
) {
    // Fill entire partition (512KB = 131072 uint32_t elements).
    uint32_t acc = 0;
    for (int i = 0; i < 131072; i++) {
        uint32_t val;
        asm volatile(
            "ld.global.cg.u32 %0, [%1];"
            : "=r"(val)
            : "l"((unsigned long long)(fill_arr + i))
        );
        acc += val;
    }

    // MRU-protect index 0 — touch it last so it's most recently used.
    uint32_t mru_val;
    asm volatile(
        "ld.global.cg.u32 %0, [%1];"
        : "=r"(mru_val)
        : "l"((unsigned long long)(fill_arr + 0))
    );

    // Overflow by exactly 1 element — forces exactly one L2 eviction.
    // Under LRU, the LRU victim is evicted, NOT index 0 (which is MRU).
    uint32_t overflow_val;
    asm volatile(
        "ld.global.cg.u32 %0, [%1];"
        : "=r"(overflow_val)
        : "l"((unsigned long long)(overflow_arr + 131072))
    );

    // Prevent dead-code elimination.
    result[0] = (uint64_t)(acc + mru_val + overflow_val);
}

__global__ void lru_probe_kernel(
    uint32_t* fill_arr,
    uint64_t* result
) {
    // L1 is clean — this kernel started fresh.
    // The load below goes directly to L2.
    asm volatile("" ::: "memory");
    uint64_t t0 = clock64();
    asm volatile("" ::: "memory");

    uint32_t probe_val;
    asm volatile(
        "ld.global.cg.u32 %0, [%1];"
        : "=r"(probe_val)
        : "l"((unsigned long long)(fill_arr + 0))
    );

    asm volatile("" ::: "memory");
    uint64_t t1 = clock64();
    asm volatile("" ::: "memory");

    result[1] = t1 - t0;        // probe latency
    result[2] = (uint64_t)probe_val;  // prevent elimination
}

// -------------------------------------------------------
// FISHER-YATES SHUFFLE (CPU-side)
// -------------------------------------------------------
void fisher_yates_shuffle(uint32_t* arr, uint32_t n, unsigned int seed) {
    for (uint32_t i = 0; i < n; i++) arr[i] = i;
    srand(seed);
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)((uint64_t)rand() * (i + 1) / ((uint64_t)RAND_MAX + 1));
        uint32_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

// -------------------------------------------------------
// MAIN
// -------------------------------------------------------
int main(void) {
    // --- 0. DEVICE QUERY ---
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("=== DEVICE ===\n");
    printf("  Name:        %s\n", prop.name);
    printf("  SM count:    %d\n", prop.multiProcessorCount);
    printf("  L2 size:     %.2f MB\n", prop.l2CacheSize / 1048576.0f);
    printf("  SMEM/SM:     %.0f KB\n", prop.sharedMemPerMultiprocessor / 1024.0f);
    if (prop.l2CacheSize != 1572864) {
        printf("  WARNING: Expected 1,572,864 bytes (1.5MB), got %d\n",
               prop.l2CacheSize);
    }

    // --- 1. MEASURE CLOCK ---
    float gpu_mhz = measure_gpu_mhz();
    printf("\n=== CLOCK ===\n");
    printf("  Measured GPU MHz: %.0f\n", gpu_mhz);
    if (gpu_mhz < 600.0f) {
        printf("  WARNING: GPU severely throttled.\n");
    }

    // --- 2. FLUSH ARRAY ---
    const int N_FLUSH = 4 * 1024 * 1024 / sizeof(uint32_t);
    uint32_t* d_flush;
    cudaMalloc(&d_flush, (size_t)N_FLUSH * sizeof(uint32_t));
    cudaMemset(d_flush, 1, (size_t)N_FLUSH * sizeof(uint32_t));

    // --- 3. OUTPUT BUFFERS ---
    uint64_t* d_cycles;
    uint64_t  h_cycles[2];
    cudaMalloc(&d_cycles, 2 * sizeof(uint64_t));

    uint64_t* d_lru;
    uint64_t  h_lru[3];
    cudaMalloc(&d_lru, 3 * sizeof(uint64_t));

    // --- 4. WORKING SET SWEEP ---
    const int N_SIZES = 7;
    size_t target_bytes[N_SIZES] = {
        256  * 1024,
        448  * 1024,
        512  * 1024,
        640  * 1024,
        1024 * 1024,
        1536 * 1024,
        3072 * 1024,
    };
    const char* size_labels[N_SIZES] = {
        "256 KB", "448 KB", "512 KB", "640 KB", "1 MB", "1.5 MB", "3 MB"
    };

    const int N_REPEAT = 5;

    printf("\n=== L2 BOUNDARY SWEEP ===\n");
    printf("  N_ITERS = n_elements (full array traversal per measurement)\n\n");
    printf("  %-10s | %-8s | %-14s | %-14s | %-12s | %s\n",
           "Size", "Elements", "cold cyc/acc", "warm cyc/acc", "Regime", "Verdict");
    printf("  %s\n",
           "-------------------------------------------------------------------------");

    // Flush L2 once before the entire sweep.
    flush_l2(d_flush, N_FLUSH);

    for (int s = 0; s < N_SIZES; s++) {
        size_t aligned_bytes = (target_bytes[s] / 128) * 128;
        uint32_t n_elements  = (uint32_t)(aligned_bytes / sizeof(uint32_t));

        // FIX: N_ITERS = n_elements.
        // The walk must visit every element to stress the full working set.
        // 2000 steps on any array only touched ~8KB regardless of array size.
        const int N_ITERS = (int)n_elements;

        uint32_t* h_arr = (uint32_t*)malloc((size_t)n_elements * sizeof(uint32_t));
        if (!h_arr) {
            printf("  ERROR: host malloc failed for %s\n", size_labels[s]);
            continue;
        }

        fisher_yates_shuffle(h_arr, n_elements, 42 + s);

        // Verify permutation — 10 hops must stay in bounds.
        {
            uint32_t check_idx = 0;
            int valid = 1;
            for (int hop = 0; hop < 10; hop++) {
                check_idx = h_arr[check_idx];
                if (check_idx >= n_elements) { valid = 0; break; }
            }
            if (!valid) {
                printf("  ERROR: permutation invalid for %s\n", size_labels[s]);
                free(h_arr);
                continue;
            }
        }

        uint32_t* d_arr;
        cudaMalloc(&d_arr, (size_t)n_elements * sizeof(uint32_t));
        cudaMemcpy(d_arr, h_arr, (size_t)n_elements * sizeof(uint32_t),
                   cudaMemcpyHostToDevice);
        free(h_arr);

        // Flush before each working set size (cold start per size).
        flush_l2(d_flush, N_FLUSH);

        uint64_t cold_cycles = 0;
        uint64_t warm_cycles[N_REPEAT - 1];

        for (int r = 0; r < N_REPEAT; r++) {
            cudaMemset(d_cycles, 0, 2 * sizeof(uint64_t));
            pchase_kernel<<<1, 1>>>(d_arr, N_ITERS, d_cycles);
            cudaDeviceSynchronize();

            cudaMemcpy(h_cycles, d_cycles, 2 * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost);

            if (h_cycles[0] == 0) {
                printf("  ERROR: zero cycles — kernel eliminated by compiler.\n");
                break;
            }

            if (r == 0) cold_cycles = h_cycles[0];
            else        warm_cycles[r-1] = h_cycles[0];
        }

        // Sort warm timings, take median.
        for (int i = 0; i < N_REPEAT - 2; i++)
            for (int j = i+1; j < N_REPEAT - 1; j++)
                if (warm_cycles[j] < warm_cycles[i]) {
                    uint64_t tmp = warm_cycles[i];
                    warm_cycles[i] = warm_cycles[j];
                    warm_cycles[j] = tmp;
                }
        uint64_t warm_median = warm_cycles[(N_REPEAT - 1) / 2];

        float cold_cpa = (float)cold_cycles / N_ITERS;
        float warm_cpa = (float)warm_median / N_ITERS;

       
        const char* regime;
        if      (cold_cpa < 250) regime = "L2 HIT";
        else if (cold_cpa < 450) regime = "BOUNDARY";
        else                     regime = "DRAM";

        const char* verdict = "ok";
        if (warm_cpa < cold_cpa * 0.5f) verdict = "WARM-UP VISIBLE";

        printf("  %-10s | %-8u | %-14.0f | %-14.0f | %-12s | %s\n",
               size_labels[s], n_elements, cold_cpa, warm_cpa, regime, verdict);

        cudaFree(d_arr);
    }

    printf("\n  SELF-CHECK:\n");
    printf("  256KB cold: should be < 250 (L2 HIT). If ~18: L1 bypass failed.\n");
    printf("  3MB cold:   should be > 450 (DRAM).   If ~400: still hitting L2.\n");
    printf("  Cliff expected between 448KB and 640KB entries.\n");

    // --- 5. LRU FINGERPRINT ---
    printf("\n=== LRU FINGERPRINT ===\n");

    const uint32_t PARTITION_ELEMENTS = 512 * 1024 / sizeof(uint32_t);

    uint32_t* d_fill;
    cudaMalloc(&d_fill, (size_t)PARTITION_ELEMENTS * sizeof(uint32_t));
    cudaMemset(d_fill, 1, (size_t)PARTITION_ELEMENTS * sizeof(uint32_t));

    uint32_t* d_overflow;
    cudaMalloc(&d_overflow, (size_t)(PARTITION_ELEMENTS + 1) * sizeof(uint32_t));
    cudaMemset(d_overflow, 2, (size_t)(PARTITION_ELEMENTS + 1) * sizeof(uint32_t));

    flush_l2(d_flush, N_FLUSH);

    cudaMemset(d_lru, 0, 3 * sizeof(uint64_t));
    lru_fill_kernel<<<1, 1>>>(d_fill, d_overflow, d_lru);
    cudaDeviceSynchronize();
    // L1 flushed at kernel boundary.
    lru_probe_kernel<<<1, 1>>>(d_fill, d_lru);
    cudaDeviceSynchronize();

    cudaMemcpy(h_lru, d_lru, 3 * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    float probe_cycles = (float)h_lru[1];
    const char* lru_verdict;
    if      (probe_cycles < 300.0f) lru_verdict = "LRU CONFIRMED";
    else if (probe_cycles < 500.0f) lru_verdict = "AMBIGUOUS";
    else                            lru_verdict = "NOT LRU";

    printf("  Probe latency (index 0 after overflow): %.0f cycles\n", probe_cycles);
    printf("  Verdict: %s\n", lru_verdict);
    printf("  < 300: LRU confirmed. Hit-rate predictions hold.\n");
    printf("  > 500: Not LRU. Eviction is sharper than modeled. Widen CIs.\n");

    // --- 6. EVICTION BOUNDARY SUMMARY ---
    printf("\n=== EVICTION BOUNDARY ===\n");
    printf("  Per-partition capacity (device query): %.0f KB\n",
           prop.l2CacheSize / (3.0f * 1024.0f));
    printf("  Expected cliff: between 448KB and 640KB in sweep above.\n");

    // --- 7. CLEANUP ---
    cudaFree(d_flush);
    cudaFree(d_cycles);
    cudaFree(d_lru);
    cudaFree(d_fill);
    cudaFree(d_overflow);

    return 0;
}