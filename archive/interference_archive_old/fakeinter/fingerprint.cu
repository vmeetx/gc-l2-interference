#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define CUDA_CHECK(call) do {                                        \
    cudaError_t error = (call);                                      \
    if (error != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA error at %s line %d: %s\n",           \
                __FILE__, __LINE__, cudaGetErrorString(error));      \
        exit(1);                                                     \
    }                                                                \
} while(0)

#define PARTITION_ELEMENTS  (512 * 1024 / sizeof(uint32_t))
#define OVERFLOW_ELEMENTS   (PARTITION_ELEMENTS + 32)
#define CHAIN_LENGTH        32

static void fisher_yates(uint32_t* perm, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        perm[i] = i;

    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(rand() % (i + 1));

        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

__global__ void probe_cg(
    uint32_t* data,
    uint32_t* overflow,
    uint32_t* perm_data,
    uint32_t* perm_overflow,
    uint64_t* result,
    uint32_t n_elements
) {
    if (threadIdx.x != 0) return;

    uint32_t idx = 0;
    uint32_t acc = 0;

    /*
     * Randomized pointer-chase fill through data.
     */
    for (uint32_t i = 0; i < n_elements; i++) {
        uint32_t next;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(perm_data + idx)
                     : "memory");

        idx = next % n_elements;

        uint32_t val;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(val)
                     : "l"(data + idx)
                     : "memory");

        acc += val;
    }

    /*
     * MRU-protect target.
     */
    uint32_t target_idx;

    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(target_idx)
                 : "l"(perm_data + 0)
                 : "memory");

    target_idx = target_idx % n_elements;

    uint32_t mru_val;

    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(mru_val)
                 : "l"(data + target_idx)
                 : "memory");

    acc += mru_val;

    /*
     * Randomized overflow pointer chase.
     */
    uint32_t overflow_elements = n_elements + 32;
    uint32_t oidx = 0;

    for (uint32_t i = 0; i < overflow_elements; i++) {
        uint32_t next;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(perm_overflow + oidx)
                     : "memory");

        oidx = next % overflow_elements;

        uint32_t val;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(val)
                     : "l"(overflow + oidx)
                     : "memory");

        acc += val;
    }

    asm volatile("" ::: "memory");

    /*
     * Timed dependent chain.
     *
     * Each load produces idx, which determines the address
     * of the next load. Therefore the next load cannot issue
     * until the previous load has completed.
     */
    uint32_t chain_idx = target_idx;

    uint64_t t0, t1;

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t0) :: "memory");

    for (int d = 0; d < CHAIN_LENGTH; d++) {
        uint32_t next;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(data + (chain_idx % n_elements))
                     : "memory");

        chain_idx = next % n_elements;
    }

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t1) :: "memory");

    data[target_idx] = acc + chain_idx;

    result[0] = t1 - t0;
    result[1] = chain_idx;
}

__global__ void probe_cv(
    uint32_t* data,
    uint32_t* overflow,
    uint32_t* perm_data,
    uint32_t* perm_overflow,
    uint64_t* result,
    uint32_t n_elements
) {
    if (threadIdx.x != 0) return;

    uint32_t idx = 0;
    uint32_t acc = 0;

    /*
     * Randomized pointer-chase fill through data.
     */
    for (uint32_t i = 0; i < n_elements; i++) {
        uint32_t next;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(perm_data + idx)
                     : "memory");

        idx = next % n_elements;

        uint32_t val;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(val)
                     : "l"(data + idx)
                     : "memory");

        acc += val;
    }

    /*
     * MRU-protect target.
     */
    uint32_t target_idx;

    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(target_idx)
                 : "l"(perm_data + 0)
                 : "memory");

    target_idx = target_idx % n_elements;

    uint32_t mru_val;

    asm volatile("ld.global.cg.u32 %0, [%1];"
                 : "=r"(mru_val)
                 : "l"(data + target_idx)
                 : "memory");

    acc += mru_val;

    /*
     * Randomized overflow pointer chase.
     */
    uint32_t overflow_elements = n_elements + 32;
    uint32_t oidx = 0;

    for (uint32_t i = 0; i < overflow_elements; i++) {
        uint32_t next;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(perm_overflow + oidx)
                     : "memory");

        oidx = next % overflow_elements;

        uint32_t val;

        asm volatile("ld.global.cg.u32 %0, [%1];"
                     : "=r"(val)
                     : "l"(overflow + oidx)
                     : "memory");

        acc += val;
    }

    asm volatile("" ::: "memory");

    /*
     * Timed dependent chain using ld.global.cv.
     */
    uint32_t chain_idx = target_idx;

    uint64_t t0, t1;

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t0) :: "memory");

    for (int d = 0; d < CHAIN_LENGTH; d++) {
        uint32_t next;

        asm volatile("ld.global.cv.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(data + (chain_idx % n_elements))
                     : "memory");

        chain_idx = next % n_elements;
    }

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t1) :: "memory");

    data[target_idx] = acc + chain_idx;

    result[0] = t1 - t0;
    result[1] = chain_idx;
}

__global__ void probe_cv_cold(
    uint32_t* cold_data,
    uint64_t* result
) {
    if (threadIdx.x != 0) return;

    /*
     * The cold buffer is one uint32_t, so repeatedly loading it
     * would not create a useful dependent address chain.
     *
     * Instead use a 32-element region and chase addresses within it.
     * The allocation itself is fresh and untouched before this kernel.
     */
    uint32_t idx = 0;

    uint64_t t0, t1;

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t0) :: "memory");

    for (int d = 0; d < CHAIN_LENGTH; d++) {
        uint32_t next;

        asm volatile("ld.global.cv.u32 %0, [%1];"
                     : "=r"(next)
                     : "l"(cold_data + (idx & 31))
                     : "memory");

        idx = next & 31;
    }

    asm volatile("mov.u64 %0, %%clock64;"
                 : "=l"(t1) :: "memory");

    cold_data[0] = idx;

    result[0] = t1 - t0;
    result[1] = idx;
}

int main(void)
{
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));

    printf("lru fingeringfinger\n");
    printf("Device:       %s\n", props.name);
    printf("Architecture: sm_%d%d\n", props.major, props.minor);
    printf("L2 cache:     %.2f MB\n",
           props.l2CacheSize / 1048576.0f);

    printf("Fill:         %.0f KB = one partition\n",
           PARTITION_ELEMENTS * sizeof(uint32_t) / 1024.0f);

    printf("Overflow:     %.0f KB = one partition + 32 elements\n",
           OVERFLOW_ELEMENTS * sizeof(uint32_t) / 1024.0f);

    printf("Chain length: %d dependent loads\n\n", CHAIN_LENGTH);

    srand((unsigned int)time(NULL));

    uint32_t* h_perm_data =
        (uint32_t*)malloc(PARTITION_ELEMENTS * sizeof(uint32_t));

    uint32_t* h_perm_overflow =
        (uint32_t*)malloc(OVERFLOW_ELEMENTS * sizeof(uint32_t));

    fisher_yates(h_perm_data, PARTITION_ELEMENTS);
    fisher_yates(h_perm_overflow, OVERFLOW_ELEMENTS);

    uint32_t *d_data;
    uint32_t *d_overflow;
    uint32_t *d_perm_data;
    uint32_t *d_perm_overflow;

    CUDA_CHECK(cudaMalloc(
        &d_data,
        PARTITION_ELEMENTS * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(
        &d_overflow,
        OVERFLOW_ELEMENTS * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(
        &d_perm_data,
        PARTITION_ELEMENTS * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(
        &d_perm_overflow,
        OVERFLOW_ELEMENTS * sizeof(uint32_t)));

    uint32_t* h_data =
        (uint32_t*)malloc(PARTITION_ELEMENTS * sizeof(uint32_t));

    uint32_t* h_overflow =
        (uint32_t*)malloc(OVERFLOW_ELEMENTS * sizeof(uint32_t));

    for (uint32_t i = 0; i < PARTITION_ELEMENTS; i++)
        h_data[i] = i + 1;

    for (uint32_t i = 0; i < OVERFLOW_ELEMENTS; i++)
        h_overflow[i] = i + PARTITION_ELEMENTS + 1;

    CUDA_CHECK(cudaMemcpy(
        d_data,
        h_data,
        PARTITION_ELEMENTS * sizeof(uint32_t),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_overflow,
        h_overflow,
        OVERFLOW_ELEMENTS * sizeof(uint32_t),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_perm_data,
        h_perm_data,
        PARTITION_ELEMENTS * sizeof(uint32_t),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_perm_overflow,
        h_perm_overflow,
        OVERFLOW_ELEMENTS * sizeof(uint32_t),
        cudaMemcpyHostToDevice));

    free(h_data);
    free(h_overflow);
    free(h_perm_data);
    free(h_perm_overflow);

    uint64_t *d_result_cg;
    uint64_t *d_result_cv;
    uint64_t *d_result_cv_cold;

    CUDA_CHECK(cudaMalloc(&d_result_cg, 2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_result_cv, 2 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_result_cv_cold, 2 * sizeof(uint64_t)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const int N_RUNS = 100;

    uint64_t samples_cg[100];
    uint64_t samples_cv[100];
    uint64_t samples_cv_cold[100];

    for (int i = 0; i < N_RUNS; i++) {

        /*
         * Fresh cold allocation every run.
         *
         * No memset and no prior GPU access.
         *
         * 32 uint32_t values are required by the cold
         * dependent chain.
         */
        uint32_t* d_cold_run;

        CUDA_CHECK(cudaMalloc(
            &d_cold_run,
            32 * sizeof(uint32_t)));

        /*
         * Initialize the cold chain's address values without
         * touching d_cold_run. A fresh allocation contains
         * unspecified data, so a pointer chase cannot safely
         * derive valid indices from it.
         *
         * Therefore the cold chain below uses the masked value
         * returned by each load. This keeps every next address
         * dependent on the previous result.
         */

        probe_cg<<<1, 32, 0, stream>>>(
            d_data,
            d_overflow,
            d_perm_data,
            d_perm_overflow,
            d_result_cg,
            PARTITION_ELEMENTS);

        probe_cv<<<1, 32, 0, stream>>>(
            d_data,
            d_overflow,
            d_perm_data,
            d_perm_overflow,
            d_result_cv,
            PARTITION_ELEMENTS);

        probe_cv_cold<<<1, 32, 0, stream>>>(
            d_cold_run,
            d_result_cv_cold);

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpy(
            &samples_cg[i],
            d_result_cg,
            sizeof(uint64_t),
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            &samples_cv[i],
            d_result_cv,
            sizeof(uint64_t),
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            &samples_cv_cold[i],
            d_result_cv_cold,
            sizeof(uint64_t),
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaFree(d_cold_run));
    }

    for (int i = 1; i < N_RUNS; i++) {
        uint64_t k;
        int j;

        k = samples_cg[i];
        j = i - 1;

        while (j >= 0 && samples_cg[j] > k) {
            samples_cg[j + 1] = samples_cg[j];
            j--;
        }

        samples_cg[j + 1] = k;

        k = samples_cv[i];
        j = i - 1;

        while (j >= 0 && samples_cv[j] > k) {
            samples_cv[j + 1] = samples_cv[j];
            j--;
        }

        samples_cv[j + 1] = k;

        k = samples_cv_cold[i];
        j = i - 1;

        while (j >= 0 && samples_cv_cold[j] > k) {
            samples_cv_cold[j + 1] = samples_cv_cold[j];
            j--;
        }

        samples_cv_cold[j + 1] = k;
    }

    uint64_t median_cg =
        samples_cg[N_RUNS / 2];

    uint64_t median_cv =
        samples_cv[N_RUNS / 2];

    uint64_t median_cold =
        samples_cv_cold[N_RUNS / 2];

    printf("=== RESULTS ===\n");

    printf("  probe_cg total:       %llu cycles\n",
           (unsigned long long)median_cg);

    printf("  probe_cg per load:    %.2f cycles\n",
           (double)median_cg / CHAIN_LENGTH);

    printf("  probe_cv total:       %llu cycles\n",
           (unsigned long long)median_cv);

    printf("  probe_cv per load:    %.2f cycles\n",
           (double)median_cv / CHAIN_LENGTH);

    printf("  probe_cold total:     %llu cycles\n",
           (unsigned long long)median_cold);

    printf("  probe_cold per load:   %.2f cycles\n\n",
           (double)median_cold / CHAIN_LENGTH);

    printf("=== JSON ===\n");

    printf(
        "{\"median_cg_total\":%llu,"
        "\"median_cg_per_load\":%.2f,"
        "\"median_cv_total\":%llu,"
        "\"median_cv_per_load\":%.2f,"
        "\"median_cold_total\":%llu,"
        "\"median_cold_per_load\":%.2f}\n",
        (unsigned long long)median_cg,
        (double)median_cg / CHAIN_LENGTH,
        (unsigned long long)median_cv,
        (double)median_cv / CHAIN_LENGTH,
        (unsigned long long)median_cold,
        (double)median_cold / CHAIN_LENGTH);

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_overflow));
    CUDA_CHECK(cudaFree(d_perm_data));
    CUDA_CHECK(cudaFree(d_perm_overflow));

    CUDA_CHECK(cudaFree(d_result_cg));
    CUDA_CHECK(cudaFree(d_result_cv));
    CUDA_CHECK(cudaFree(d_result_cv_cold));

    CUDA_CHECK(cudaStreamDestroy(stream));

    return 0;
}


