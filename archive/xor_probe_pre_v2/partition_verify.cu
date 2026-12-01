// REPO HEADER (2026-10-22). Purpose: three adversarial tests of the bit-0 partition hypothesis. Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda partition_verify.cu -o partition_verify
// Run: ./partition_verify. Not yet run. NaN medians are not filtered in kmeans2 (REPO_REPORT H12-adjacent note).
// partition_verify.cu — does L2 partition follow bit 0 of the 4 KB page index?  Three tests, no hardcoded threshold.
// Build (cluster): nvcc -O2 -arch=sm_90 -std=c++17 -lcuda partition_verify.cu -o partition_verify
// Each page: 128 MB flush, untimed warm cycle, 512 timed hops from SM 0, median of 20 reps.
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

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static const int PAGE_ELEMS = 1024, HOPS = 512, REPS = 20, PIN_BLOCKS = 2048, TARGET_SM = 0;
static const size_t PAGE = 4096, FLUSH_BYTES = 128ull << 20;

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

// Only blocks on TARGET_SM run; atomicAdd on claim lets one of them proceed.
__global__ void chase_page(const uint32_t* __restrict__ page, unsigned int* claim, long long* out) {
    if (threadIdx.x != 0) return;
    unsigned int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if ((int)sm != TARGET_SM) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    const volatile uint32_t* vp = page;
    uint32_t idx = 0;
    #pragma unroll 1
    for (int r = 0; r < PAGE_ELEMS; ++r) {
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
    out[0] = clock_dep(idx) - c0;
    out[1] = (long long)idx;
    out[2] = 1;
}

static uint32_t* g_flush = nullptr;
static unsigned int* g_claim = nullptr;
static long long* g_out = nullptr;

static void build_page_chain(uint32_t* dst, std::mt19937_64& rng) {
    std::vector<uint32_t> h(PAGE_ELEMS);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = PAGE_ELEMS - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < PAGE_ELEMS; ++i) dst[h[i]] = h[(i + 1) % PAGE_ELEMS];
}

// Uploads one chain into each of the first npages pages of buf.
static void upload_chains(uint32_t* buf, int npages, std::mt19937_64& rng) {
    std::vector<uint32_t> host((size_t)npages * PAGE_ELEMS);
    for (int p = 0; p < npages; ++p) build_page_chain(&host[(size_t)p * PAGE_ELEMS], rng);
    CK(cudaMemcpy(buf, host.data(), host.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
}

// Median cycles per hop for the page at `page`, from TARGET_SM.  Returns NaN if no launch ran there.
static double measure(const uint32_t* page) {
    std::vector<double> reps;
    for (int r = 0; r < REPS; ++r) {
        flush_l2<<<264, 256>>>(g_flush, FLUSH_BYTES / sizeof(uint32_t));
        CK(cudaMemset(g_claim, 0, sizeof(unsigned int)));
        CK(cudaMemset(g_out, 0, 3 * sizeof(long long)));
        chase_page<<<PIN_BLOCKS, 32>>>(page, g_claim, g_out);
        CK(cudaDeviceSynchronize());
        long long h[3];
        CK(cudaMemcpy(h, g_out, sizeof(h), cudaMemcpyDeviceToHost));
        if (h[2] == 1) reps.push_back((double)h[0] / HOPS);
    }
    if (reps.empty()) return NAN;
    std::sort(reps.begin(), reps.end());
    return reps[reps.size() / 2];
}

static std::vector<double> measure_pages(uint32_t* buf, int first, int n) {
    std::vector<double> m(n);
    for (int i = 0; i < n; ++i) m[i] = measure(buf + (size_t)(first + i) * PAGE_ELEMS);
    return m;
}

struct Km { std::vector<int> label; double lo, hi; };

// 1-D k-means, k = 2.  label 0 = low cluster, 1 = high cluster.
static Km kmeans2(const std::vector<double>& x) {
    Km k;
    k.lo = *std::min_element(x.begin(), x.end());
    k.hi = *std::max_element(x.begin(), x.end());
    k.label.assign(x.size(), 0);
    for (int it = 0; it < 100; ++it) {
        double sl = 0, sh = 0; int nl = 0, nh = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            k.label[i] = std::abs(x[i] - k.hi) < std::abs(x[i] - k.lo) ? 1 : 0;
            if (k.label[i]) { sh += x[i]; ++nh; } else { sl += x[i]; ++nl; }
        }
        if (nl) k.lo = sl / nl;
        if (nh) k.hi = sh / nh;
    }
    return k;
}

static std::string label_string(const std::vector<int>& label, size_t from, size_t to) {
    std::string s;
    for (size_t i = from; i < to; ++i) s += (char)('0' + label[i]);
    return s;
}

static bool alternates(const std::vector<int>& label, size_t from, size_t to) {
    for (size_t i = from; i + 1 < to; ++i) if (label[i] == label[i + 1]) return false;
    return true;
}

int main() {
    CK(cudaFree(0));
    CK(cudaMalloc(&g_flush, FLUSH_BYTES));
    CK(cudaMemset(g_flush, 0, FLUSH_BYTES));
    CK(cudaMalloc(&g_claim, sizeof(unsigned int)));
    CK(cudaMalloc(&g_out, 3 * sizeof(long long)));
    std::mt19937_64 rng(12345);

    std::vector<std::string> passed, failed, inconclusive;
    std::vector<double> gaps;

    // Test 1: strict alternation over 64 pages in one 256 KB allocation.
    {
        uint32_t* buf = nullptr;
        CK(cudaMalloc(&buf, 256 * 1024));
        upload_chains(buf, 64, rng);
        const std::vector<double> m = measure_pages(buf, 0, 64);
        const Km k = kmeans2(m);
        const bool ok = alternates(k.label, 0, 64);
        gaps.push_back(k.hi - k.lo);
        printf("Test 1 labels: %s\n", label_string(k.label, 0, 64).c_str());
        printf("Test 1 centroids: low=%.1f high=%.1f gap=%.1f cycles\n", k.lo, k.hi, k.hi - k.lo);
        printf("Test 1 %s: adjacent pages must differ\n", ok ? "PASS" : "FAIL");
        (ok ? passed : failed).push_back("test1");
        cudaFree(buf);
    }

    // Test 2: pages 32..63 vs 0..31 of one 512 KB allocation.  Even shift, so same pattern expected.
    {
        uint32_t* buf = nullptr;
        CK(cudaMalloc(&buf, 512 * 1024));
        upload_chains(buf, 64, rng);
        const std::vector<double> m = measure_pages(buf, 0, 64);
        const Km k = kmeans2(m);
        const std::string first = label_string(k.label, 0, 32);
        const std::string second = label_string(k.label, 32, 64);
        int agree = 0;
        for (int i = 0; i < 32; ++i) agree += (k.label[i] == k.label[32 + i]);
        const bool ok = agree == 32;
        gaps.push_back(k.hi - k.lo);
        printf("Test 2 pages 0..31:  %s\n", first.c_str());
        printf("Test 2 pages 32..63: %s\n", second.c_str());
        printf("Test 2 centroids: low=%.1f high=%.1f gap=%.1f cycles\n", k.lo, k.hi, k.hi - k.lo);
        printf("Test 2 agreement: %d / 32\n", agree);
        printf("Test 2 %s: second half must match first half exactly\n", ok ? "PASS" : "FAIL");
        (ok ? passed : failed).push_back("test2");
        cudaFree(buf);
    }

    // Test 3: buffer X, free it, allocate Y the same size.  Labels of Y use X's threshold.
    {
        uint32_t* X = nullptr;
        CK(cudaMalloc(&X, 256 * 1024));
        std::mt19937_64 chain_rng(777);
        upload_chains(X, 16, chain_rng);
        const std::vector<double> mX = measure_pages(X, 0, 16);
        const Km kX = kmeans2(mX);
        gaps.push_back(kX.hi - kX.lo);
        const double thresh = (kX.lo + kX.hi) / 2.0;
        const std::string sX = label_string(kX.label, 0, 16);

        CK(cudaFree(X));
        uint32_t* Y = nullptr;
        CK(cudaMalloc(&Y, 256 * 1024));
        std::mt19937_64 chain_rng2(777);
        upload_chains(Y, 16, chain_rng2);
        const std::vector<double> mY = measure_pages(Y, 0, 16);
        std::string sY;
        std::vector<int> labY(16);
        for (int i = 0; i < 16; ++i) {
            labY[i] = mY[i] > thresh ? 1 : 0;
            sY += (char)('0' + labY[i]);
        }
        const long long delta_pages = ((long long)((char*)Y - (char*)X)) / (long long)PAGE;
        const bool match = sX == sY;
        const bool alt = alternates(labY, 0, 16);
        printf("Test 3 X labels: %s\n", sX.c_str());
        printf("Test 3 Y labels: %s\n", sY.c_str());
        printf("Test 3 X centroids: low=%.1f high=%.1f gap=%.1f cycles\n", kX.lo, kX.hi, kX.hi - kX.lo);
        printf("Test 3 address delta: %lld pages\n", delta_pages);
        if (delta_pages != 0) {
            printf("Test 3 INCONCLUSIVE: Y landed at a different address\n");
            inconclusive.push_back("test3");
        } else if (match && alt) {
            printf("Test 3 PASS: Y matches X and alternates\n");
            passed.push_back("test3");
        } else {
            printf("Test 3 FAIL: Y does not match X or does not alternate\n");
            failed.push_back("test3");
        }
        cudaFree(Y);
    }

    printf("\nPassed: ");
    for (const auto& s : passed) printf("%s ", s.c_str());
    printf("\nFailed: ");
    for (const auto& s : failed) printf("%s ", s.c_str());
    printf("\nInconclusive: ");
    for (const auto& s : inconclusive) printf("%s ", s.c_str());
    printf("\nGaps (cycles): ");
    for (double g : gaps) printf("%.1f ", g);
    printf("\n");
    bool all_small = !gaps.empty();
    for (double g : gaps) if (!(g < 5.0)) all_small = false;
    if (all_small) printf("WARN: gap too small, partition signal may be noise\n");

    cudaFree(g_flush);
    cudaFree(g_claim);
    cudaFree(g_out);
    return 0;
}
