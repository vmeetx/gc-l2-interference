// hardware_verify.cu
// Verifies every hardware assumption made in the paper against your actual 3050.
// Run this first before any measurement. If anything prints MISMATCH, the
// corresponding model assumption needs revision before you proceed.

#include <cuda_runtime.h>
#include <stdio.h>
#include <algorithm>
#include <math.h>

// ============================================================
// KERNEL 1: SM COUNT
// Each block reports its SM ID. Count unique SMs that respond.
// Assumption: 20 SMs on RTX 3050 laptop
// ============================================================
__global__ void count_sms(int* sm_ids, int n_blocks) {
    int smid;
    asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
    sm_ids[blockIdx.x] = smid;
}

// ============================================================
// KERNEL 2: WARP SIZE
// threadIdx.x should max at 31 (0-indexed) in a 32-thread warp
// Assumption: warp size = 32
// ============================================================
__global__ void check_warp_size(int* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = warpSize;  // CUDA built-in: always 32 on NVIDIA
    }
}

// ============================================================
// KERNEL 3: L2 CAPACITY
// P-chase with increasing working set sizes.
// Latency jumps when working set exceeds L2 → that's your real L2 size.
// Assumption: 4MB L2 on RTX 3050
// ============================================================
__global__ void p_chase_latency(
    int* arr,       // pointer-chase array of size N
    int N,          // number of int elements (N * 4 bytes = working set)
    long long* out  // output: measured latency in cycles
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // Single thread only — warp switching hides latency otherwise

    int idx = 0;
    // Warmup: touch all N elements to load into L2
    for (int i = 0; i < N; i++) idx = arr[idx];

    // Timed probe: one more dependent load
    // If N fit in L2: this is an L2 hit (~200-270 cycles on Ampere)
    // If N exceeded L2: this is an HBM miss (~500+ cycles)
    long long t0 = clock64();
    idx = arr[idx];
    long long t1 = clock64();

    out[0] = t1 - t0;
    arr[0] = idx;  // prevent elimination
}

// ============================================================
// KERNEL 4: SHARED MEMORY PER SM
// Query how much SMEM is available per block.
// Assumption: 48KB SRAM per SM (configurable up to 100KB on sm_86)
// ============================================================
__global__ void check_smem(int* out) {
    // Declare maximum possible static SMEM and check it compiles
    // sm_86 supports up to 100KB dynamic SMEM per block
    extern __shared__ float dynamic_smem[];
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dynamic_smem[0] = 1.0f;  // write to confirm it's accessible
        out[0] = (int)(dynamic_smem[0]);  // should read back 1
    }
}

// ============================================================
// KERNEL 5: DISPATCH LATENCY
// Null kernel timing: measures CPU→GPU dispatch overhead.
// Assumption: ~200μs on 3050 (vs ~30μs on H100)
// ============================================================
__global__ void null_kernel() {}

// ============================================================
// KERNEL 6: CLOCK FREQUENCY
// Read the SM clock rate to calibrate cycle→time conversion.
// Assumption: ~1.1-1.5 GHz on RTX 3050 laptop (thermal throttled)
// ============================================================
__global__ void check_clock(long long* cycles_out, long long* time_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    long long c0 = clock64();
    long long t0;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));

    // Busy wait ~1M cycles
    long long c = c0;
    while (c - c0 < 1000000LL) c = clock64();

    long long t1;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t1));

    cycles_out[0] = c - c0;
    time_out[0]   = t1 - t0;  // nanoseconds elapsed
}

// ============================================================
// KERNEL 7: CONCURRENT EXECUTION CHECK
// Two kernels in separate streams, both logging SM IDs.
// Checks whether co-execution is actually achievable on 20 SMs.
// Assumption: small grids co-execute on 3050
// ============================================================
__global__ void concurrent_probe(int* sm_ids, float* data, int N, int iters) {
    int smid;
    asm volatile("mov.u32 %0, %smid;" : "=r"(smid));
    sm_ids[blockIdx.x] = smid;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int it = 0; it < iters; it++)
        for (int i = idx; i < N; i += gridDim.x * blockDim.x)
            acc += data[i] * 0.99f;
    if (idx < N) data[idx] = acc;
}

// ============================================================
// HOST: BUILD SEQUENTIAL POINTER-CHASE ARRAY
// arr[0]→arr[1]→...→arr[N-1]→arr[0]
// Following the chain touches every element exactly once per cycle
// ============================================================
void build_chase(int* h_arr, int N) {
    for (int i = 0; i < N; i++) h_arr[i] = (i + 1) % N;
}

int main() {
    printf("==============================================\n");
    printf(" HARDWARE ASSUMPTION VERIFICATION — RTX 3050\n");
    printf("==============================================\n\n");

    // --------------------------------------------------------
    // 0. DEVICE PROPERTIES — ground truth from CUDA runtime
    // --------------------------------------------------------
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("--- DEVICE IDENTITY ---\n");
    printf("Name:              %s\n", prop.name);
    printf("Compute capability: sm_%d%d\n", prop.major, prop.minor);
    printf("  Paper assumes:    sm_86\n");
    if (prop.major == 8 && prop.minor == 6)
        printf("  STATUS: MATCH\n\n");
    else
        printf("  STATUS: MISMATCH — update -arch flag and re-check all assumptions\n\n");

    // --------------------------------------------------------
    // 1. SM COUNT
    // --------------------------------------------------------
    printf("--- SM COUNT ---\n");
    printf("Runtime reports:   %d SMs\n", prop.multiProcessorCount);
    printf("Paper assumes:     20 SMs\n");
    if (prop.multiProcessorCount == 20)
        printf("STATUS: MATCH\n\n");
    else
        printf("STATUS: MISMATCH — wave quantization model needs update\n\n");

    // Empirical SM count: launch 200 blocks, count unique SM IDs
    int n_probe_blocks = 200;
    int *d_sm_ids, *h_sm_ids;
    h_sm_ids = new int[n_probe_blocks];
    cudaMalloc(&d_sm_ids, n_probe_blocks * sizeof(int));
    count_sms<<<n_probe_blocks, 1>>>(d_sm_ids, n_probe_blocks);
    cudaDeviceSynchronize();
    cudaMemcpy(h_sm_ids, d_sm_ids, n_probe_blocks * sizeof(int),
               cudaMemcpyDeviceToHost);

    // Count unique SM IDs
    bool seen[256] = {};
    int unique_sms = 0;
    for (int i = 0; i < n_probe_blocks; i++) {
        if (!seen[h_sm_ids[i]]) { seen[h_sm_ids[i]] = true; unique_sms++; }
    }
    printf("Empirical SM count (from %d blocks): %d unique SMs\n",
           n_probe_blocks, unique_sms);
    printf("Max SM ID seen: %d\n\n",
           *std::max_element(h_sm_ids, h_sm_ids + n_probe_blocks));

    // --------------------------------------------------------
    // 2. WARP SIZE
    // --------------------------------------------------------
    printf("--- WARP SIZE ---\n");
    printf("Runtime reports:   %d\n", prop.warpSize);
    printf("Paper assumes:     32\n");
    printf("STATUS: %s\n\n", prop.warpSize == 32 ? "MATCH" : "MISMATCH");

    // --------------------------------------------------------
    // 3. L2 CACHE SIZE
    // --------------------------------------------------------
    printf("--- L2 CACHE SIZE ---\n");
    printf("Runtime reports:   %d bytes (%.1f MB)\n",
           prop.l2CacheSize, prop.l2CacheSize / 1048576.0f);
    printf("Paper assumes:     4MB\n");
    if (abs(prop.l2CacheSize - 4*1024*1024) < 512*1024)
        printf("STATUS: MATCH\n\n");
    else
        printf("STATUS: MISMATCH — all working set thresholds need recalculation\n\n");

    // Empirical L2 size: P-chase at increasing working set sizes
    // Look for the latency cliff — that's the real L2 boundary
    printf("Empirical L2 boundary sweep (cycle counts):\n");
    printf("  Working set | Cycles | Interpretation\n");
    printf("  ------------|--------|---------------\n");

    // Test sizes: 1MB, 2MB, 3MB, 4MB, 5MB, 6MB, 8MB
    int test_sizes_mb[] = {1, 2, 3, 4, 5, 6, 8};
    int n_tests = 7;
    long long prev_cycles = 0;

    for (int t = 0; t < n_tests; t++) {
        int size_bytes = test_sizes_mb[t] * 1024 * 1024;
        int N = size_bytes / sizeof(int);  // number of int elements

        int *d_arr, *h_arr;
        long long *d_out, h_out;
        h_arr = new int[N];
        build_chase(h_arr, N);
        cudaMalloc(&d_arr, size_bytes);
        cudaMalloc(&d_out, sizeof(long long));
        cudaMemcpy(d_arr, h_arr, size_bytes, cudaMemcpyHostToDevice);

        // Run 5 times, take minimum (most cache-warm result)
        long long min_cycles = 1e18;
        for (int r = 0; r < 5; r++) {
            p_chase_latency<<<1, 1>>>(d_arr, N, d_out);
            cudaDeviceSynchronize();
            cudaMemcpy(&h_out, d_out, sizeof(long long),
                       cudaMemcpyDeviceToHost);
            if (h_out < min_cycles) min_cycles = h_out;
        }

        const char* interp;
        if (min_cycles < 350)       interp = "L2 hit (fits in cache)";
        else if (min_cycles < 500)  interp = "L2/HBM boundary";
        else                        interp = "HBM miss (exceeds cache)";

        printf("  %4d MB      | %6lld | %s\n",
               test_sizes_mb[t], min_cycles, interp);

        delete[] h_arr;
        cudaFree(d_arr);
        cudaFree(d_out);
        prev_cycles = min_cycles;
    }
    printf("\n");

    // --------------------------------------------------------
    // 4. SHARED MEMORY PER SM
    // --------------------------------------------------------
    printf("--- SHARED MEMORY PER SM ---\n");
    printf("Runtime reports:   %zu bytes (%.0f KB) per block\n",
           prop.sharedMemPerBlock, prop.sharedMemPerBlock / 1024.0f);
    printf("Runtime max:       %zu bytes (%.0f KB) per SM\n",
           prop.sharedMemPerMultiprocessor,
           prop.sharedMemPerMultiprocessor / 1024.0f);
    printf("Paper assumes:     48KB per SM\n");

    // Verify: launch with 48KB dynamic SMEM
    int *d_smem_out;
    cudaMalloc(&d_smem_out, sizeof(int));
    check_smem<<<1, 32, 48*1024>>>(d_smem_out);
    cudaError_t smem_err = cudaDeviceSynchronize();
    if (smem_err == cudaSuccess)
        printf("STATUS: 48KB dynamic SMEM confirmed accessible\n\n");
    else
        printf("STATUS: MISMATCH — %s\n\n", cudaGetErrorString(smem_err));

    // --------------------------------------------------------
    // 5. DISPATCH LATENCY
    // --------------------------------------------------------
    printf("--- KERNEL DISPATCH LATENCY ---\n");
    printf("Paper assumes:     ~200us on 3050\n");

    // Warmup
    for (int i = 0; i < 100; i++) null_kernel<<<1,1>>>();
    cudaDeviceSynchronize();

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    float dispatch_timings[1000];
    for (int i = 0; i < 1000; i++) {
        cudaEventRecord(ev_start);
        null_kernel<<<1,1>>>();
        cudaEventRecord(ev_stop);
        cudaEventSynchronize(ev_stop);
        float ms;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        dispatch_timings[i] = ms * 1000.0f;  // to microseconds
    }
    std::sort(dispatch_timings, dispatch_timings + 1000);
    printf("Measured P50:      %.1f us\n", dispatch_timings[499]);
    printf("Measured P90:      %.1f us\n", dispatch_timings[899]);
    printf("Measured P95:      %.1f us\n", dispatch_timings[949]);
    printf("Measured P99:      %.1f us\n\n", dispatch_timings[989]);

    // --------------------------------------------------------
    // 6. CLOCK FREQUENCY
    // --------------------------------------------------------
    printf("--- SM CLOCK FREQUENCY ---\n");
    printf("Runtime reports:   %d MHz\n", prop.clockRate / 1000);
    printf("Paper assumes:     ~1100-1500 MHz (thermally throttled laptop)\n");

    long long *d_cycles, *d_time;
    long long h_cycles, h_time_ns;
    cudaMalloc(&d_cycles, sizeof(long long));
    cudaMalloc(&d_time,   sizeof(long long));
    check_clock<<<1, 1>>>(d_cycles, d_time);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_cycles, d_cycles, sizeof(long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_time_ns, d_time,  sizeof(long long), cudaMemcpyDeviceToHost);

    float measured_mhz = (float)h_cycles / (float)h_time_ns * 1000.0f;
    printf("Measured (live):   %.0f MHz\n", measured_mhz);
    printf("  (lower than spec = thermal throttling — affects δ variance)\n\n");

    // --------------------------------------------------------
    // 7. MEMORY BANDWIDTH
    // --------------------------------------------------------
    printf("--- MEMORY BANDWIDTH ---\n");
    printf("Runtime reports:   %.1f GB/s theoretical peak\n",
           2.0f * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6f);
    printf("Paper assumes:     60-70%% achieved = ~100-120 GB/s\n");
    printf("  (measure with: ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global"
           "_op_ld.sum.per_second)\n\n");

    // --------------------------------------------------------
    // 8. REGISTERS PER SM
    // --------------------------------------------------------
    printf("--- REGISTERS PER SM ---\n");
    printf("Runtime reports:   %d registers per SM\n",
           prop.regsPerMultiprocessor);
    printf("Paper assumes:     65536 (64K) registers per SM\n");
    printf("STATUS: %s\n\n",
           prop.regsPerMultiprocessor == 65536 ? "MATCH" : "MISMATCH");

    // --------------------------------------------------------
    // 9. MAX THREADS PER SM (warp slot ceiling)
    // --------------------------------------------------------
    printf("--- MAX THREADS PER SM (warp slot ceiling) ---\n");
    printf("Runtime reports:   %d threads = %d warps per SM\n",
           prop.maxThreadsPerMultiProcessor,
           prop.maxThreadsPerMultiProcessor / 32);
    printf("Paper assumes:     1536 threads = 48 warps per SM\n");
    printf("STATUS: %s\n\n",
           prop.maxThreadsPerMultiProcessor == 1536 ? "MATCH" : "MISMATCH");

    // --------------------------------------------------------
    // 10. CONCURRENT KERNEL EXECUTION
    // --------------------------------------------------------
    printf("--- CONCURRENT KERNEL EXECUTION ---\n");
    printf("Runtime reports:   concurrent kernels supported: %s\n",
           prop.concurrentKernels ? "YES" : "NO");
    printf("Paper assumes:     YES (required for all interference measurements)\n");

    if (!prop.concurrentKernels) {
        printf("STATUS: MISMATCH — concurrent execution not supported\n");
        printf("  This GPU cannot run the interference experiments.\n\n");
    } else {
        // Actually test it: launch two small kernels in separate streams
        // and check that SM IDs overlap (proving co-execution)
        int grid = 4;  // small: 4 blocks each, leaves 12 SMs free
        int *d_sm_a, *d_sm_b, *h_sm_a, *h_sm_b;
        float *d_data_a, *d_data_b;
        int data_n = 1024;
        h_sm_a = new int[grid]; h_sm_b = new int[grid];
        cudaMalloc(&d_sm_a,   grid * sizeof(int));
        cudaMalloc(&d_sm_b,   grid * sizeof(int));
        cudaMalloc(&d_data_a, data_n * sizeof(float));
        cudaMalloc(&d_data_b, data_n * sizeof(float));

        cudaStream_t s1, s2;
        cudaStreamCreate(&s1);
        cudaStreamCreate(&s2);

        // Launch both into separate streams simultaneously
        concurrent_probe<<<grid, 32, 0, s1>>>(d_sm_a, d_data_a, data_n, 10000);
        concurrent_probe<<<grid, 32, 0, s2>>>(d_sm_b, d_data_b, data_n, 10000);
        cudaDeviceSynchronize();

        cudaMemcpy(h_sm_a, d_sm_a, grid*sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sm_b, d_sm_b, grid*sizeof(int), cudaMemcpyDeviceToHost);

        // Compute ρ: fraction of kernel A blocks sharing SM with kernel B
        bool sm_b_set[256] = {};
        for (int i = 0; i < grid; i++) sm_b_set[h_sm_b[i]] = true;
        int shared = 0;
        for (int i = 0; i < grid; i++) if (sm_b_set[h_sm_a[i]]) shared++;
        float rho = (float)shared / grid;

        printf("SMs used by kernel A: ");
        for (int i = 0; i < grid; i++) printf("%d ", h_sm_a[i]);
        printf("\nSMs used by kernel B: ");
        for (int i = 0; i < grid; i++) printf("%d ", h_sm_b[i]);
        printf("\nMeasured rho (SM overlap): %.2f\n", rho);

        if (rho > 0)
            printf("STATUS: INTRA-SM co-execution confirmed (Class III measurable)\n");
        else
            printf("STATUS: INTER-SM only (Class III requires smaller grids)\n");
        printf("\n");

        delete[] h_sm_a; delete[] h_sm_b;
        cudaFree(d_sm_a); cudaFree(d_sm_b);
        cudaFree(d_data_a); cudaFree(d_data_b);
        cudaStreamDestroy(s1); cudaStreamDestroy(s2);
    }

    // --------------------------------------------------------
    // SUMMARY
    // --------------------------------------------------------
    printf("==============================================\n");
    printf(" SUMMARY — check any MISMATCH lines above\n");
    printf(" Key numbers for paper:\n");
    printf("   SM count:        %d\n", prop.multiProcessorCount);
    printf("   L2 size:         %.1f MB\n", prop.l2CacheSize/1048576.0f);
    printf("   Warp slots/SM:   %d\n", prop.maxThreadsPerMultiProcessor/32);
    printf("   SMEM/SM:         %.0f KB\n",
           prop.sharedMemPerMultiprocessor/1024.0f);
    printf("   Dispatch P95:    %.1f us\n", dispatch_timings[949]);
    printf("   Clock (live):    %.0f MHz\n", measured_mhz);
    printf("==============================================\n");

    cudaFree(d_sm_ids);
    delete[] h_sm_ids;
    return 0;
}