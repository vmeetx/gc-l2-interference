// gt_resolution_probe.cu -- round 7 STEP 0: measure %globaltimer's actual update granularity
// on this driver/GPU. One thread, 10,000 back-to-back reads, held in global memory (so the
// host can read it back -- same deviation from "local memory" that gilman_slice.cu will need,
// noted here first since this is the simpler of the two). Reports the distinct nonzero
// increments seen, so "every timing claim in round 6/7" has a measured floor instead of an
// assumed one (NVIDIA's docs cite ~1 us on some parts; this does not assume that number).
//
// Build:  nvcc -O2 -arch=sm_90 gt_resolution_probe.cu -o gt_resolution_probe
// Run:    ./gt_resolution_probe
//
// NOT RUN: no GPU available on this machine (compile-checked only, in WSL, no CUDA device).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <map>

#define CK(x) do { cudaError_t _e=(x); if(_e!=cudaSuccess){ \
    fprintf(stderr,"CUDA error %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e)); exit(1);} } while(0)

static const int N = 10000;

__global__ void k_gt_probe(unsigned long long* __restrict__ out, int n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    for (int i = 0; i < n; ++i) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        out[i] = t;
    }
}

int main() {
    unsigned long long* d_out;
    CK(cudaMalloc(&d_out, N * sizeof(unsigned long long)));
    k_gt_probe<<<1, 1>>>(d_out, N);
    CK(cudaDeviceSynchronize());

    std::vector<unsigned long long> h(N);
    CK(cudaMemcpy(h.data(), d_out, N * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    cudaFree(d_out);

    std::map<unsigned long long, int> diff_hist;
    unsigned long long min_nonzero = ~0ULL;
    int zero_diffs = 0;
    for (int i = 1; i < N; ++i) {
        unsigned long long d = h[i] - h[i - 1];
        diff_hist[d]++;
        if (d == 0) ++zero_diffs;
        else if (d < min_nonzero) min_nonzero = d;
    }

    printf("N=%d reads, zero-diffs=%d (two consecutive reads returned the same value)\n", N, zero_diffs);
    printf("min nonzero consecutive diff (ns) = %llu  <-- measured resolution floor\n",
           (unsigned long long)min_nonzero);
    printf("distinct diff values seen: %zu\n", diff_hist.size());
    printf("top 10 most common diffs (ns : count):\n");
    std::vector<std::pair<unsigned long long,int>> v(diff_hist.begin(), diff_hist.end());
    std::sort(v.begin(), v.end(), [](auto&a, auto&b){ return a.second > b.second; });
    for (size_t i = 0; i < v.size() && i < 10; ++i)
        printf("  %llu : %d\n", v[i].first, v[i].second);
    return 0;
}
