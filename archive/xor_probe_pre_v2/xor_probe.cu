// NON-CANONICAL (2026-10-22): a reconstruction written in this conversation. It did NOT produce the 11-cycle-gap run or the 0.797 pair-rule value.
// The canonical source is the cluster copy ~/scp/xor_probe.cu (pending scp). Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda xor_probe.cu -o xor_probe
// xor_probe.cu — map the L2 partition from data: pointer-chase latency to 16 pages, measured from every SM.
// Build (cluster): nvcc -O2 -arch=sm_90 -std=c++17 -lcuda xor_probe.cu -o xor_probe
// Outputs: lat_matrix.tsv (one row per SM), and the per-SM and per-page clusterings printed to stdout.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const int NPAGES = 16, REPS = 20, PAGE_ELEMS = 1024, HOPS = 512, PIN_BLOCKS = 2048;
static const size_t PAGE = 4096, PROBE_BYTES = (size_t)NPAGES * PAGE, FLUSH_BYTES = 128ull << 20;
static const double NaN_ = NAN;

__device__ __forceinline__ long long clock_dep(uint32_t dep) {
    long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) : "r"(dep) : "memory");
    return c;
}

__global__ void flush_l2(const uint32_t* __restrict__ p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i) : "memory");
    }
}

// Blocks on target_sm race on atomicAdd(claim); the winner runs the warm pass and the timed chase.
// out[0] = cycles over the timed pass, out[1] = final idx, out[2] = 1 if this launch ran.
__global__ void chase_page(const uint32_t* __restrict__ page, int target_sm, unsigned int* claim, long long* out, int cold) {
    if (threadIdx.x != 0) return;
    unsigned int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if ((int)sm != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    const volatile uint32_t* vp = page;
    uint32_t idx = 0;
    #pragma unroll 1
    for (int r = 0; !cold && r < PAGE_ELEMS; ++r) {     // warm cycle, skipped in cold mode
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    long long c0;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
    #pragma unroll 1
    for (int r = 0; r < HOPS; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    const long long c1 = clock_dep(idx);
    out[0] = c1 - c0;
    out[1] = (long long)idx;
    out[2] = 1;
}

static void build_page_chain(uint32_t* dst, std::mt19937_64& rng) {
    std::vector<uint32_t> h(PAGE_ELEMS);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = PAGE_ELEMS - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < PAGE_ELEMS; ++i) dst[h[i]] = h[(i + 1) % PAGE_ELEMS];
}

static int g_cold = 0;   // set by --cold: skip the warm cycle before the timed chase

// Median cycles per hop for one (sm, page) over REPS launches.  NaN if no launch ran on sm.
static double measure(uint32_t* buf, uint32_t* flush, unsigned int* d_claim, long long* d_out, int sm, int page) {
    std::vector<double> reps;
    for (int r = 0; r < REPS; ++r) {
        flush_l2<<<264, 256>>>(flush, FLUSH_BYTES / sizeof(uint32_t));
        CK(cudaMemset(d_claim, 0, sizeof(unsigned int)));
        CK(cudaMemset(d_out, 0, 3 * sizeof(long long)));
        chase_page<<<PIN_BLOCKS, 32>>>(buf + (size_t)page * PAGE_ELEMS, sm, d_claim, d_out, g_cold);
        CK(cudaDeviceSynchronize());
        long long h[3];
        CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
        if (h[2] == 1) reps.push_back((double)h[0] / HOPS);
    }
    if (reps.empty()) return NaN_;
    std::sort(reps.begin(), reps.end());
    return reps[reps.size() / 2];
}

// 1-D k-means, k = 2, on the finite entries.  label[i] = 1 for the high cluster, -1 for NaN inputs.
static void kmeans2(const std::vector<double>& x, std::vector<int>& label, double& lo, double& hi) {
    std::vector<double> v;
    for (double d : x) if (std::isfinite(d)) v.push_back(d);
    lo = *std::min_element(v.begin(), v.end());
    hi = *std::max_element(v.begin(), v.end());
    label.assign(x.size(), -1);
    for (int it = 0; it < 100; ++it) {
        double sl = 0, sh = 0; int nl = 0, nh = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i])) continue;
            label[i] = std::abs(x[i] - hi) < std::abs(x[i] - lo) ? 1 : 0;
            if (label[i]) { sh += x[i]; ++nh; } else { sl += x[i]; ++nl; }
        }
        if (nl) lo = sl / nl;
        if (nh) hi = sh / nh;
    }
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--cold")) g_cold = 1;
    printf("# mode=%s\n", g_cold ? "COLD" : "WARM");
    CK(cudaFree(0));
    int nsm = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));

    std::vector<uint32_t> host((size_t)NPAGES * PAGE_ELEMS);
    std::mt19937_64 rng(12345);
    for (int p = 0; p < NPAGES; ++p) build_page_chain(&host[(size_t)p * PAGE_ELEMS], rng);
    uint32_t* buf = nullptr;
    uint32_t* flush = nullptr;
    unsigned int* d_claim = nullptr;
    long long* d_out = nullptr;
    CK(cudaMalloc(&buf, PROBE_BYTES));
    CK(cudaMalloc(&flush, FLUSH_BYTES));
    CK(cudaMalloc(&d_claim, sizeof(unsigned int)));
    CK(cudaMalloc(&d_out, 3 * sizeof(long long)));
    CK(cudaMemcpy(buf, host.data(), PROBE_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemset(flush, 0, FLUSH_BYTES));
    CK(cudaDeviceSynchronize());

    // lat[sm][page]: median cycles per hop, NaN where no block ran on that SM.
    std::vector<std::vector<double>> lat(nsm, std::vector<double>(NPAGES, NaN_));
    for (int sm = 0; sm < nsm; ++sm)
        for (int p = 0; p < NPAGES; ++p)
            lat[sm][p] = measure(buf, flush, d_claim, d_out, sm, p);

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

    // Per-SM mean across the 16 pages.
    std::vector<double> sm_mean(nsm, NaN_);
    for (int sm = 0; sm < nsm; ++sm) {
        double s = 0; int n = 0;
        for (int p = 0; p < NPAGES; ++p) if (std::isfinite(lat[sm][p])) { s += lat[sm][p]; ++n; }
        if (n == NPAGES) sm_mean[sm] = s / n;
    }
    printf("# per-SM mean distribution (20 bins)\n");
    double vmin = 1e30, vmax = -1e30;
    for (double m : sm_mean) if (std::isfinite(m)) { vmin = std::min(vmin, m); vmax = std::max(vmax, m); }
    int bins[20] = {0};
    for (double m : sm_mean)
        if (std::isfinite(m) && vmax > vmin) bins[std::min(19, (int)((m - vmin) / (vmax - vmin) * 20))]++;
    for (int b = 0; b < 20; ++b) printf("%7.1f | %s\n", vmin + (vmax - vmin) * b / 20, std::string(bins[b], '#').c_str());

    std::vector<int> sm_label;
    double sm_lo, sm_hi;
    kmeans2(sm_mean, sm_label, sm_lo, sm_hi);
    std::string low_list, high_list;
    int n_low = 0, n_high = 0;
    for (int sm = 0; sm < nsm; ++sm) {
        if (sm_label[sm] == 1) { high_list += std::to_string(sm) + " "; ++n_high; }
        else if (sm_label[sm] == 0) { low_list += std::to_string(sm) + " "; ++n_low; }
    }
    printf("SM clusters: low centroid=%.1f cyc (%d SMs), high centroid=%.1f cyc (%d SMs)\n", sm_lo, n_low, sm_hi, n_high);
    printf("low cluster SMs: %s\n", low_list.c_str());
    printf("high cluster SMs: %s\n", high_list.c_str());

    // Per-page clustering across SMs.  Page label = 1 if most SMs that see the page as the high cluster.
    std::vector<int> page_label(NPAGES, -1);
    printf("# per-page SM label strings (1 = high latency from that SM)\n");
    for (int p = 0; p < NPAGES; ++p) {
        std::vector<double> col(nsm);
        for (int sm = 0; sm < nsm; ++sm) col[sm] = lat[sm][p];
        std::vector<int> lab;
        double lo, hi;
        kmeans2(col, lab, lo, hi);
        std::string s;
        int hi_count = 0, valid = 0;
        for (int sm = 0; sm < nsm; ++sm) {
            s += lab[sm] < 0 ? '?' : (char)('0' + lab[sm]);
            if (lab[sm] >= 0) { ++valid; hi_count += lab[sm]; }
        }
        page_label[p] = (valid && hi_count * 2 > valid) ? 1 : 0;
        printf("page %2d (lo=%.1f hi=%.1f): %s\n", p, lo, hi, s.c_str());
    }

    // DGNA prediction (and inverse) and aligned-pair rule, on the per-page labels.
    int agree = 0, split = 0, pairs = 0;
    for (int p = 0; p < NPAGES; ++p) {
        const int x = p % 16;
        const int pred = ((x + 1 - (x >= 8)) / 2) % 2;
        agree += (page_label[p] == pred);
    }
    for (int j = 0; j < NPAGES / 2; ++j) { split += (page_label[2 * j] != page_label[2 * j + 1]); ++pairs; }
    const double a = agree / (double)NPAGES;
    printf("DGNA agreement=%.3f  inverted=%.3f  max=%.3f\n", a, 1.0 - a, std::max(a, 1.0 - a));
    printf("pair rule: %.3f of aligned pairs have different labels\n", pairs ? split / (double)pairs : 0.0);

    cudaFree(buf);
    cudaFree(flush);
    cudaFree(d_claim);
    cudaFree(d_out);
    return 0;
}
