// NON-CANONICAL (2026-10-22): does not produce 0.797 (impossible with 8 pairs; equals 51/64 of a 128-page variant). Canonical copy pending scp from the cluster.
// Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda xor_probe_working.cu -o xor_probe_working
// xor_probe.cu — L2 partition probe from every SM: warm, flush, then timed pointer chase in one kernel.
// Build (cluster): nvcc -O2 -arch=sm_90 -std=c++17 -lcuda xor_probe.cu -o xor_probe
// Outputs: lat_matrix.tsv, pages.csv, and the SM / page clusterings printed to stdout.
// NOTE: this file is xor_probe_working.cu; the build line above names xor_probe.cu.
// Only chase_page, init_flush, and the flush and probe loops run on the GPU; everything else is host code.
// Host headers. No driver API (cuda.h) is used by this file.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

// CK(x): evaluates the CUDA runtime call x on the host. On error prints file, line, and message to stderr, then exit(1). Does not touch device state itself.
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

// NPAGES = pages probed; REPS = launches per (SM, page); PAGE_ELEMS = 1024 uint32 entries = one 4 KB page;
// HOPS = timed chase steps; PIN_BLOCKS = blocks per chase launch (only one of them does the work).
static const int NPAGES = 16, REPS = 20, PAGE_ELEMS = 1024, HOPS = 512, PIN_BLOCKS = 2048;
// PAGE = 4096 bytes. PROBE_BYTES = 16 pages = 64 KB probe buffer in device memory.
static const size_t PAGE = 4096, PROBE_BYTES = (size_t)NPAGES * PAGE;
// Flush buffer length in floats (not bytes): 100 MB / 4 = 26214400 floats. The flush loop walks this many elements.
static const size_t FLUSH_FLOATS = (100ull << 20) / sizeof(float);   // 100 MB

// clock_dep(dep): device helper. Reads the 64-bit SM cycle counter and takes dep as an input, so the read is ordered after dep is available. Runs on the calling thread. Side effects: none on L1, L2, or HBM.
__device__ __forceinline__ long long clock_dep(uint32_t dep) {
    long long c;
    // PTX: mov.u64 from clock64 into c. Input operand dep forces the instruction to wait for dep (the chain index produced by the last load). volatile and memory clobber: not moved past other volatile asm or memory operations.
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) : "r"(dep) : "memory");
    return c;
}

// init_flush(p, n): device kernel. Grid-stride loop writes 1.0f to p[0..n). Runs on all threads of its launch (host launch in main, default stream). Units: floats. Side effects: stores go through L2 and allocate or evict flush-buffer lines; the resulting L2 state is not inspected.
__global__ void init_flush(float* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = 1.0f;
}

// chase_page(page, target_sm, claim, out, flush_arr, flush_n): device kernel, launched as 2048 blocks of 32 threads on the default stream.
// page = 1024-entry chain (one 4 KB page). target_sm = SM id to measure from. claim = device word zeroed by the host before each launch. out = 3 device longs. flush_arr and flush_n = the 100 MB flush buffer.
// Only blocks on target_sm run; atomicAdd on claim lets exactly one of them proceed.  Thread 0:
// untimed warm cycle, then the 100 MB flush, then the timed 512-hop chase.
// out[0] = cycles over the timed chase (host divides by HOPS), out[1] = final chain index, out[2] = 1 if this launch ran on target_sm and won the claim, else 0.
// Side effects: the warm pass fills L2 with the page lines; the flush streams 100 MB through L2 and evicts them; timed steps read through L2 (ld.global.cg, L1 bypassed).
__global__ void chase_page(const uint32_t* __restrict__ page, int target_sm, unsigned int* claim, long long* out,
                           const float* __restrict__ flush_arr, size_t flush_n) {
    // Gate: only thread 0 of each block does any work. The other 31 threads return at once.
    if (threadIdx.x != 0) return;
    unsigned int sm;
    // PTX: mov.u32 from smid: id of the SM this block is resident on. No side effects. Blocks stay on one SM for their lifetime, so this single read identifies the SM for the whole block.
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    // Blocks on other SMs return without touching memory.
    if ((int)sm != target_sm) return;
    // atomicAdd on claim (device-wide atomic, performed at L2): the first block to arrive gets 0 and proceeds; later arrivals get nonzero and return. Exactly one block per launch runs the probe. Side effect: one atomic transaction on the claim word.
    if (atomicAdd(claim, 1u) != 0u) return;
    // vp: volatile pointer to the page, so every load is re-issued and not held in a register.
    const volatile uint32_t* vp = page;
    uint32_t idx = 0;
    // Keep the loop from being unrolled, so each load stays a separate dependent step.
    #pragma unroll 1
    // Warm pass: 1024 dependent loads = one full cycle of the chain (index 0 back to 0). Untimed. Purpose: bring the page 32 cache lines into L2 from this SM side. Result discarded.
    for (int r = 0; r < PAGE_ELEMS; ++r) {                  // untimed warm cycle
        uint32_t v;
        // PTX ld.global.cg.u32: 4-byte load, cached at L2 only (L1 bypassed). Address = vp + idx. Result v becomes the next idx, so each load depends on the previous one.
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    // Flush pass: thread 0 alone walks all 26214400 floats of flush_arr with ld.global.cg, one load per iteration. Purpose: evict this page lines from L2 before the timed pass. Eviction is assumed here, not verified. Slow: one thread issues 100 MB of loads per launch.
    for (size_t i = 0; i < flush_n; i++) {                  // flush: evict probe lines from L2
        float v;
        // PTX ld.global.cg.f32: one float into a register, L2-only caching. The line is allocated in L2, possibly evicting probe lines.
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(flush_arr + i) : "memory");
        // Empty asm with +f on v: makes the compiler treat v as used, but emits no SASS, so the load is not forced to finish before the next flush iteration or before the timer read below. Loads may still be in flight when the timer starts.
        asm volatile("" : "+f"(v) :: "memory");
    }
    // Start timestamp variable (written by the asm on the next line).
    long long c0;
    // PTX mov.u64 from clock64: start of the timed window. No data dependency on any prior load. Ordered after the earlier volatile asm only; the last flush loads may still be outstanding.
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
    // Timed pass: 512 dependent loads continuing from idx = 0 (the warm cycle returns to 0). Each step address depends on the previous step value.
    #pragma unroll 1
    for (int r = 0; r < HOPS; ++r) {                        // timed chase
        uint32_t v;
        // PTX ld.global.cg.u32 timed step: L2 hit if the line is resident (after the first touch of each line); miss to HBM otherwise.
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    // Stop timestamp. clock_dep(idx) depends on the last timed step value, so it issues only after that load has returned. out[0] = end minus start, in SM cycles over the 512 steps.
    out[0] = clock_dep(idx) - c0;
    // Final index: keeps the chain walk live. Sanity value only; not checked.
    out[1] = (long long)idx;
    // Marks this launch as having run on target_sm and won the claim.
    out[2] = 1;
}

// build_page_chain(dst, rng): host helper. Writes one single-cycle chain over local indices 0..1023 into dst (1024 uint32). Method: Fisher-Yates permutation h, then next[h[i]] = h[(i+1) mod 1024]. Units: element indices. No device side effects.
static void build_page_chain(uint32_t* dst, std::mt19937_64& rng) {
    std::vector<uint32_t> h(PAGE_ELEMS);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = PAGE_ELEMS - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < PAGE_ELEMS; ++i) dst[h[i]] = h[(i + 1) % PAGE_ELEMS];
}

// measure(page, flush, claim, out, sm): host helper. Runs REPS launches of chase_page for one (page, SM). Each launch: zero claim and out, launch, synchronize, copy out back, keep out[0]/HOPS (SM cycles per hop) only if out[2] equals 1. Returns the upper median of kept samples, or NaN if none ran on sm. Side effect: every launch streams 100 MB through L2 before timing.
// Median cycles per hop for one (sm, page) over REPS launches.  NaN if none ran on sm.
static double measure(const uint32_t* page, const float* flush, unsigned int* d_claim, long long* d_out, int sm) {
    std::vector<double> reps;
    for (int r = 0; r < REPS; ++r) {
        // Host-issued memset on the default stream: zero the claim word for this launch.
        CK(cudaMemset(d_claim, 0, sizeof(unsigned int)));
        // Zero the 3-long output so out[2] stays 0 unless the launch sets it.
        CK(cudaMemset(d_out, 0, 3 * sizeof(long long)));
        // Launch: 2048 blocks of 32 threads on the default stream. Only the winning block on sm does work. Passes the page pointer, target SM, claim word, output, and the flush buffer.
        chase_page<<<PIN_BLOCKS, 32>>>(page, sm, d_claim, d_out, flush, FLUSH_FLOATS);
        // Block the host until the launch completes (also surfaces device-side launch errors).
        CK(cudaDeviceSynchronize());
        long long h[3];
        // Copy the 24-byte output from device to host (synchronous).
        CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
        // Keep this launch only if it ran on sm and won the claim.
        if (h[2] == 1) reps.push_back((double)h[0] / HOPS);
    }
    // No valid sample for this (SM, page): NaN. Downstream code treats NaN as missing.
    if (reps.empty()) return NAN;
    std::sort(reps.begin(), reps.end());
    // Median: sort the kept samples and take index size/2 (upper median for an even count).
    return reps[reps.size() / 2];
}

// Km: result of kmeans2. label[i] = 1 for the high cluster, 0 for the low cluster, -1 for a non-finite input. lo and hi are the two centroids, in the units of the input.
struct Km { std::vector<int> label; double lo, hi; };

// kmeans2(x): host helper. Centroids start at the min and max of the finite entries; 100 Lloyd iterations; no convergence test and no significance test, so two clusters are always returned. Units: same as x (cycles).
// Undefined behavior if x has no finite entries: min_element and max_element are dereferenced at end().
// 1-D k-means, k = 2 on the finite entries.  label 1 = high, 0 = low, -1 = NaN input.
static Km kmeans2(const std::vector<double>& x) {
    Km k;
    std::vector<double> v;
    for (double d : x) if (std::isfinite(d)) v.push_back(d);
    k.lo = *std::min_element(v.begin(), v.end());
    k.hi = *std::max_element(v.begin(), v.end());
    k.label.assign(x.size(), -1);
    for (int it = 0; it < 100; ++it) {
        double sl = 0, sh = 0; int nl = 0, nh = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i])) continue;
            k.label[i] = std::abs(x[i] - k.hi) < std::abs(x[i] - k.lo) ? 1 : 0;
            if (k.label[i]) { sh += x[i]; ++nh; } else { sl += x[i]; ++nl; }
        }
        if (nl) k.lo = sl / nl;
        if (nh) k.hi = sh / nh;
    }
    return k;
}

// main(): host driver. Allocates the 64 KB probe buffer, the 100 MB flush buffer, the claim word, and the output word. Measures lat[sm][page] for every SM and pages 0..15, then clusters SMs and pages, and writes lat_matrix.tsv and pages.csv. Device: whichever device the CUDA runtime selects for this process. The code sets no device and prints none.
int main() {
    // Initializes the runtime and the primary context on the current device. Frees nothing.
    CK(cudaFree(0));
    int nsm = 0;
    // SM count of the current device (device attribute query, no side effects). Sets the SM sweep range.
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));

    // Host chain storage: NPAGES x 1024 uint32 entries.
    std::vector<uint32_t> host((size_t)NPAGES * PAGE_ELEMS);
    // Fixed-seed host RNG: chains are identical across runs and depend on the page index, not on any address.
    std::mt19937_64 rng(12345);
    for (int p = 0; p < NPAGES; ++p) build_page_chain(&host[(size_t)p * PAGE_ELEMS], rng);
    uint32_t* probe = nullptr;
    float* flush = nullptr;
    unsigned int* d_claim = nullptr;
    long long* d_out = nullptr;
    // Device allocation of the 64 KB probe buffer. Runtime allocator; base alignment is not checked or printed.
    CK(cudaMalloc(&probe, PROBE_BYTES));
    // Host to device copy of all 16 page chains (synchronous). Writes DRAM. L2 state afterward is not examined.
    CK(cudaMemcpy(probe, host.data(), PROBE_BYTES, cudaMemcpyHostToDevice));
    // Device allocation of the 100 MB flush buffer.
    CK(cudaMalloc(&flush, FLUSH_FLOATS * sizeof(float)));
    // Launch init_flush on the default stream (264 blocks of 256 threads). Writes every flush element: 100 MB of stores.
    init_flush<<<264, 256>>>(flush, FLUSH_FLOATS);
    // Device allocation of the claim word.
    CK(cudaMalloc(&d_claim, sizeof(unsigned int)));
    // Device allocation of the 3-long output.
    CK(cudaMalloc(&d_out, 3 * sizeof(long long)));
    // Wait for init_flush to finish before probing.
    CK(cudaDeviceSynchronize());

    // lat[sm][page]: median SM cycles per hop. NaN marks an (SM, page) pair with no valid sample.
    std::vector<std::vector<double>> lat(nsm, std::vector<double>(NPAGES, NAN));
    // Sweep every SM (outer loop) and every page 0..15 (inner loop). Each measure() call issues REPS flush-plus-probe launches.
    for (int sm = 0; sm < nsm; ++sm)
        for (int p = 0; p < NPAGES; ++p)
            lat[sm][p] = measure(probe + (size_t)p * PAGE_ELEMS, flush, d_claim, d_out, sm);

    // Latency matrix output. Missing samples print as nan.
    FILE* f = fopen("lat_matrix.tsv", "w");
    if (f) {
        fprintf(f, "sm");
        for (int p = 0; p < NPAGES; ++p) fprintf(f, "\tpage%d", p);
        fprintf(f, "\n");
        for (int sm = 0; sm < nsm; ++sm) {
            fprintf(f, "%d", sm);
            for (int p = 0; p < NPAGES; ++p) fprintf(f, "\t%.1f", lat[sm][p]);
            fprintf(f, "\n");
        }
        fclose(f);
    }

    // Per-SM mean across the 16 pages, and k-means on those means.
    // Per-SM mean over the 16 pages. An SM with any NaN page stays NaN and drops out of the SM clustering.
    std::vector<double> sm_mean(nsm, NAN);
    for (int sm = 0; sm < nsm; ++sm) {
        double s = 0; int n = 0;
        for (int p = 0; p < NPAGES; ++p) if (std::isfinite(lat[sm][p])) { s += lat[sm][p]; ++n; }
        if (n == NPAGES) sm_mean[sm] = s / n;
    }
    // Two-cluster split of SMs by their 16-page mean latency. Degenerate if fewer than two SMs have a valid mean.
    const Km skm = kmeans2(sm_mean);
    std::string low_list, high_list;
    int n_low = 0, n_high = 0;
    for (int sm = 0; sm < nsm; ++sm) {
        if (skm.label[sm] == 1) { high_list += std::to_string(sm) + " "; ++n_high; }
        else if (skm.label[sm] == 0) { low_list += std::to_string(sm) + " "; ++n_low; }
    }
    // Report the SM split: centroids in cycles, cluster sizes, and the gap between centroids.
    printf("SM clusters: low centroid=%.1f cyc (%d SMs), high centroid=%.1f cyc (%d SMs), gap=%.1f\n",
           skm.lo, n_low, skm.hi, n_high, skm.hi - skm.lo);
    printf("low cluster SMs: %s\n", low_list.c_str());
    printf("high cluster SMs: %s\n", high_list.c_str());

    // Per-page clustering across SMs.  Page label = 1 if most SMs that see the page as high.
    // Per-page label, filled below: 1 if more than half of the valid SMs for that page fall in its high cluster, else 0.
    std::vector<int> page_label(NPAGES, -1);
    printf("# per-page SM label strings (1 = high latency from that SM)\n");
    for (int p = 0; p < NPAGES; ++p) {
        std::vector<double> col(nsm);
        for (int sm = 0; sm < nsm; ++sm) col[sm] = lat[sm][p];
        // Per-page two-cluster split across all SM latencies for this page. Forced into two clusters; no significance test.
        const Km k = kmeans2(col);
        std::string s;
        int hi_count = 0, valid = 0;
        for (int sm = 0; sm < nsm; ++sm) {
            s += k.label[sm] < 0 ? '?' : (char)('0' + k.label[sm]);
            if (k.label[sm] >= 0) { ++valid; hi_count += k.label[sm]; }
        }
        // Page label: majority of the valid SMs labeled high.
        page_label[p] = (valid && hi_count * 2 > valid) ? 1 : 0;
        printf("page %2d (lo=%.1f hi=%.1f): %s\n", p, k.lo, k.hi, s.c_str());
    }

    // DGNA prediction (and inverse) and aligned-pair rule, on the per-page labels.
    int agree = 0, split = 0, pairs = 0;
    for (int p = 0; p < NPAGES; ++p) {
        const int x = p % 16;
        // DGNA prediction for page p: x = p mod 16; pred = ((x + 1 - (x >= 8)) / 2) mod 2. agree counts pages whose page label equals pred.
        const int pred = ((x + 1 - (x >= 8)) / 2) % 2;
        agree += (page_label[p] == pred);
    }
    // Pair rule over pairs (2j, 2j+1), j = 0 to 7: split counts pairs whose two page labels differ.
    for (int j = 0; j < NPAGES / 2; ++j) { split += (page_label[2 * j] != page_label[2 * j + 1]); ++pairs; }
    // a = agreement fraction over the 16 pages.
    const double a = agree / (double)NPAGES;
    // inverted = 1 - a: agreement with the inverted prediction, computed as a complement. max = max(a, 1 - a).
    printf("DGNA agreement=%.3f  inverted=%.3f  max=%.3f\n", a, 1.0 - a, std::max(a, 1.0 - a));
    // Fraction of the 8 aligned pairs whose two labels differ.
    printf("pair rule: %.3f of aligned pairs have different labels\n", pairs ? split / (double)pairs : 0.0);

    // Per-page output: page index, byte offset of the page within the probe buffer, page label.
    f = fopen("pages.csv", "w");
    if (f) {
        fprintf(f, "page,offset_bytes,page_label\n");
        for (int p = 0; p < NPAGES; ++p) fprintf(f, "%d,%zu,%d\n", p, (size_t)p * PAGE, page_label[p]);
        fclose(f);
    }

    // Release device buffers. cudaFree may synchronize the device before freeing.
    cudaFree(probe);
    cudaFree(flush);
    cudaFree(d_claim);
    cudaFree(d_out);
    return 0;
}
