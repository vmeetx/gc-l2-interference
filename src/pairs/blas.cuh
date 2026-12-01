// blas.cuh -- cuBLASLt bf16 wrappers.
// Layout (every shape): D[M x N] = op(A)[M x K] * B[K x N], column-major, opA = T, opB = N:
//   A stored K x M (lda = K), B stored K x N (ldb = K), C = D stored M x N (ldd = M).
//   bf16 A/B/C/D, CUBLAS_COMPUTE_32F, scale type CUDA_R_32F, alpha = 1, beta = 0, 32 MiB workspace.
// Algo: heuristic top-1 chosen ONCE per process per shape (with the first handle that asks), logged
// (CUBLASLT_ALGO_CONFIG_ID, TILE_ID, STAGES_ID) and reused for every launch in every context (G3).
// One cublasLtHandle_t per context, created after cuCtxSetCurrent; every matmul is preceded by the
// same context assertion LAUNCH uses.
#pragma once
#include "ctx.cuh"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <map>
#include <random>
#include <cmath>

#define LT(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    perr::fatal("CUBLASLT", #x, cublasLtGetStatusString(s_), __FILE__, __LINE__); } while (0)

typedef __nv_bfloat16 bf16;

struct GemmShape { std::string name; int M, N, K; };

struct LtPlan {
    GemmShape sh;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, ld = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_needed = 0;
    int algo_id = -1;
    unsigned tile = 0, stages = 0;
    double max_rel_err = -1;     // CPU reference check result
    int lt_idx = -1, returned = 0, lt_count = 8;   // --lt-algo / --lt-count (tuner G1, BE only): heuristic candidate index; -1 = top-1 (default)
    std::string cfg;                 // --lt-algo: algo config JSON (splitK, reduction, CTA swizzling, custom option, cluster)
    std::string log() const {
        char b[256];
        snprintf(b, sizeof b, "%s M=%d N=%d K=%d algo_id=%d tile=%u stages=%u ws=%zu max_rel_err=%.3g",
                 sh.name.c_str(), sh.M, sh.N, sh.K, algo_id, tile, stages, ws_needed, max_rel_err);
        return b;
    }
};
inline std::map<std::string, LtPlan>& lt_plans() { static std::map<std::string, LtPlan> m; return m; }

static const size_t kLtWorkspace = (size_t)32 << 20;

struct LtCtx {
    Part* part = nullptr;
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
};
inline void lt_init(LtCtx& L, Part& p) {
    use(p);
    L.part = &p;
    LT(cublasLtCreate(&L.h));
    CK(cudaMalloc(&L.ws, kLtWorkspace));
}

inline std::string lt_key(const GemmShape& s, int idx) { return idx < 0 ? s.name : s.name + "#lt" + std::to_string(idx); }
// idx >= 0 (--lt-algo, BE only): request 8 candidates, use candidate idx; its own cache key, so it never
// replaces the default top-1 plan of the same shape. idx < 0: unchanged top-1 path.
inline LtPlan& lt_plan(LtCtx& L, const GemmShape& s, int idx = -1, int count = 8) {   // count: --lt-count (<= 32)
    auto& m = lt_plans();
    auto it = m.find(lt_key(s, idx));
    if (it != m.end()) return it->second;
    use(*L.part);
    LtPlan P; P.sh = s;
    LT(cublasLtMatmulDescCreate(&P.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT(cublasLtMatmulDescSetAttribute(P.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    LT(cublasLtMatmulDescSetAttribute(P.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    LT(cublasLtMatrixLayoutCreate(&P.la, CUDA_R_16BF, s.K, s.M, s.K));
    LT(cublasLtMatrixLayoutCreate(&P.lb, CUDA_R_16BF, s.K, s.N, s.K));
    LT(cublasLtMatrixLayoutCreate(&P.ld, CUDA_R_16BF, s.M, s.N, s.M));
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    size_t wsb = kLtWorkspace;
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb));
    cublasLtMatmulHeuristicResult_t rs[32] = {};
    cublasLtMatmulHeuristicResult_t& res = rs[0];
    int returned = 0;
    LT(cublasLtMatmulAlgoGetHeuristic(L.h, P.op, P.la, P.lb, P.ld, P.ld, pref, idx < 0 ? 1 : count, rs, &returned));
    LT(cublasLtMatmulPreferenceDestroy(pref));
    pairs_assert_fatal("LT_HEURISTIC", returned > 0, s.name + " returnedResults=" + std::to_string(returned));
    if (idx >= 0 && (idx >= returned || rs[idx].state != CUBLAS_STATUS_SUCCESS)) {
        fprintf(stderr, "LT_ALGO_UNAVAILABLE n=%d returned=%d\n", idx, returned);
        perr::die(6);   // distinct exit code: the cell is recorded as failed, never silently top-1
    }
    const cublasLtMatmulHeuristicResult_t& pick = idx < 0 ? res : rs[idx];
    P.algo = pick.algo;
    P.ws_needed = pick.workspaceSize;
    P.lt_idx = idx; P.returned = returned; P.lt_count = count;
    size_t w = 0;
    int id = -1; uint32_t tile = 0, stages = 0;
    LT(cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &w));
    LT(cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile, &w));
    LT(cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof stages, &w));
    P.algo_id = id; P.tile = tile; P.stages = stages;
    if (idx >= 0) {   // extra config attributes; status ignored (an attribute absent in this cuBLASLt stays 0)
        uint32_t sk = 0, red = 0, swz = 0, cust = 0; uint16_t cl = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof swz, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof cust, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof cl, &w);
        char c[256];
        snprintf(c, sizeof c, "\"lt_idx\":%d,\"lt_count\":%d,\"returned\":%d,\"splitk_num\":%u,\"reduction_scheme\":%u,\"cta_swizzling\":%u,"
                 "\"custom_option\":%u,\"cluster_shape_id\":%u,\"waves_count\":%g", idx, count, returned, sk, red, swz, cust, (unsigned)cl, (double)pick.wavesCount);
        P.cfg = c;
    }
    auto& ref = m.emplace(lt_key(s, idx), P).first->second;
    printf("[lt] picked once: %s\n", ref.log().c_str());
    return ref;
}

// G3: the algo passed to every matmul is the plan's, unchanged since it was picked.
inline std::atomic<long>& lt_algo_mismatch() { static std::atomic<long> n{0}; return n; }

inline void lt_matmul(LtCtx& L, LtPlan& P, const bf16* A, const bf16* B, bf16* D, cudaStream_t st) {
    ctx_assert(*L.part, "cublasLtMatmul");
    int id = -1; size_t w = 0;
    LT(cublasLtMatmulAlgoConfigGetAttribute(&P.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &w));
    if (id != P.algo_id) ++lt_algo_mismatch();
    const float alpha = 1.0f, beta = 0.0f;
    LT(cublasLtMatmul(L.h, P.op, &alpha, A, P.la, B, P.lb, &beta, D, P.ld, D, P.ld,
                      &P.algo, L.ws, kLtWorkspace, st));
}

// ---- operands: one contiguous allocation (A, then B, then D), filled deterministically -------
// Value of element i of a buffer with salt s: k/128 for an integer k in [-128, 127] (exact in bf16).
__host__ __device__ inline float fill_val(size_t i, uint32_t salt) {
    uint32_t x = (uint32_t)i * 2654435761u ^ salt;
    x ^= x >> 15;
    return (float)((int)((x >> 7) & 0xffu) - 128) / 128.0f;
}
__global__ void k_fill_bf16(bf16* p, size_t n, uint32_t salt) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = __float2bfloat16(fill_val(i, salt));
}

struct GemmBufs {
    GemmShape sh;
    char* base = nullptr;
    size_t bytes = 0;
    bf16 *A = nullptr, *B = nullptr, *D = nullptr;
    uint32_t saltA = 0x1234567u, saltB = 0x7654321u;
};
inline size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

// Allocate in part p's context (made current here) and fill A and B.
inline void gemm_alloc(GemmBufs& g, Part& p, const GemmShape& s) {
    use(p);
    g.sh = s;
    size_t na = (size_t)s.K * s.M, nb = (size_t)s.K * s.N, nd = (size_t)s.M * s.N;
    size_t oa = 0, ob = align256(na * 2), od = ob + align256(nb * 2);
    g.bytes = od + align256(nd * 2);
    CK(cudaMalloc((void**)&g.base, g.bytes));
    g.A = (bf16*)(g.base + oa); g.B = (bf16*)(g.base + ob); g.D = (bf16*)(g.base + od);
    LAUNCH(p, k_fill_bf16<<<256, 256, 0, p.s()>>>(g.A, na, g.saltA));
    LAUNCH(p, k_fill_bf16<<<256, 256, 0, p.s()>>>(g.B, nb, g.saltB));
    CK(cudaMemsetAsync(g.D, 0, nd * 2, p.s()));
    CU(cuStreamSynchronize(p.st));
}

// CPU reference: run the plan once on g, then compare 64 sampled outputs (always including (0,0)
// and (M-1,N-1)) with a double-precision dot product of the same bf16 inputs.
// rel = |d - ref| / max(|ref|, rms(ref over the samples)); PASS iff max rel < 2e-2. Fail -> exit 3.
inline double lt_check(LtCtx& L, LtPlan& P, GemmBufs& g) {
    use(*L.part);
    lt_matmul(L, P, g.A, g.B, g.D, L.part->s());
    CU(cuStreamSynchronize(L.part->st));
    const GemmShape& s = g.sh;
    std::mt19937 rng(12345u);
    std::vector<std::pair<int, int>> ij{{0, 0}, {s.M - 1, s.N - 1}};
    while (ij.size() < 64) ij.push_back({(int)(rng() % (unsigned)s.M), (int)(rng() % (unsigned)s.N)});
    std::vector<double> ref(ij.size()), got(ij.size());
    double ss = 0;
    for (size_t t = 0; t < ij.size(); ++t) {
        int i = ij[t].first, j = ij[t].second;
        double acc = 0;
        for (int k = 0; k < s.K; ++k)
            acc += (double)fill_val((size_t)k + (size_t)i * s.K, g.saltA) * (double)fill_val((size_t)k + (size_t)j * s.K, g.saltB);
        ref[t] = acc; ss += acc * acc;
        bf16 d;
        CK(cudaMemcpy(&d, g.D + (size_t)i + (size_t)j * s.M, sizeof d, cudaMemcpyDeviceToHost));
        got[t] = (double)__bfloat162float(d);
    }
    double rms = std::sqrt(ss / ij.size()), mx = 0;
    for (size_t t = 0; t < ij.size(); ++t)
        mx = std::max(mx, std::fabs(got[t] - ref[t]) / std::max(std::fabs(ref[t]), std::max(rms, 1e-30)));
    P.max_rel_err = mx;
    char b[256];   // T-build: kernel ID + configuration on the PASS line
    snprintf(b, sizeof b, "%s algo_id=%d tile=%u stages=%u max_rel_err=%.3g (64 samples, limit 2e-2)", s.name.c_str(),
             P.algo_id, (unsigned)P.tile, (unsigned)P.stages, mx);
    pairs_assert_fatal("LT_CPU_REF", mx < 2e-2, b);
    return mx;
}

// ============================================================================================
// cublasGemmEx path (amendment 2, section 12): PyTorch's default CUDA call for x @ W^T.
// Same GemmBufs as the cuBLASLt path: A = activations x (row-major [M,K] = column-major K x M),
// B = weight W stored [N,K] row-major (= column-major K x N, ldb = K). PyTorch's F.linear issues
//   cublasGemmEx(T, N, m=N, n=M, k=K, W (lda=K), x (ldb=K), out (ldc=N)), bf16 in/out,
//   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
// so out is column-major N x M = row-major [M,N]: element (i, j) of x @ W^T sits at D[j + i*N].
// One cublasHandle per green context, created after cuCtxSetCurrent, bound to the partition stream,
// with its own 32 MiB workspace. The algorithm is chosen inside cuBLAS (not observable; logged as such).
// ============================================================================================
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) \
    perr::fatal("CUBLAS", #x, cublasGetStatusString(s_), __FILE__, __LINE__); } while (0)

struct GxCtx {
    Part* part = nullptr;
    cublasHandle_t h = nullptr;
    void* ws = nullptr;
};
inline void gx_init(GxCtx& G, Part& p) {
    use(p);
    G.part = &p;
    CB(cublasCreate(&G.h));
    CB(cublasSetStream(G.h, p.s()));
    CK(cudaMalloc(&G.ws, kLtWorkspace));
    CB(cublasSetWorkspace(G.h, G.ws, kLtWorkspace));
}
inline void gx_matmul(GxCtx& G, const GemmShape& s, const bf16* A, const bf16* B, bf16* D) {
    ctx_assert(*G.part, "cublasGemmEx");
    const float alpha = 1.0f, beta = 0.0f;
    CB(cublasGemmEx(G.h, CUBLAS_OP_T, CUBLAS_OP_N, s.N, s.M, s.K, &alpha, B, CUDA_R_16BF, s.K, A, CUDA_R_16BF, s.K,
                    &beta, D, CUDA_R_16BF, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// CPU reference for the gemmex path: same 64 samples, tolerance and rel definition as lt_check.
inline double gx_check(GxCtx& G, GemmBufs& g) {
    use(*G.part);
    gx_matmul(G, g.sh, g.A, g.B, g.D);
    CU(cuStreamSynchronize(G.part->st));
    const GemmShape& s = g.sh;
    std::mt19937 rng(12345u);
    std::vector<std::pair<int, int>> ij{{0, 0}, {s.M - 1, s.N - 1}};
    while (ij.size() < 64) ij.push_back({(int)(rng() % (unsigned)s.M), (int)(rng() % (unsigned)s.N)});
    std::vector<double> ref(ij.size()), got(ij.size());
    double ss = 0;
    for (size_t t = 0; t < ij.size(); ++t) {
        int i = ij[t].first, j = ij[t].second;
        double acc = 0;
        for (int k = 0; k < s.K; ++k)
            acc += (double)fill_val((size_t)k + (size_t)i * s.K, g.saltA) * (double)fill_val((size_t)k + (size_t)j * s.K, g.saltB);
        ref[t] = acc; ss += acc * acc;
        bf16 d;
        CK(cudaMemcpy(&d, g.D + (size_t)j + (size_t)i * s.N, sizeof d, cudaMemcpyDeviceToHost));
        got[t] = (double)__bfloat162float(d);
    }
    double rms = std::sqrt(ss / ij.size()), mx = 0;
    for (size_t t = 0; t < ij.size(); ++t)
        mx = std::max(mx, std::fabs(got[t] - ref[t]) / std::max(std::fabs(ref[t]), std::max(rms, 1e-30)));
    char b[160];
    snprintf(b, sizeof b, "%s gemmex max_rel_err=%.3g (64 samples, limit 2e-2)", s.name.c_str(), mx);
    pairs_assert_fatal("GX_CPU_REF", mx < 2e-2, b);
    return mx;
}

// G3 (amendment 3): a fresh heuristic query with the plan's descriptors and the same workspace
// preference, at the end of the process; returns the algo id / tile / stages it picks now.
inline void lt_requery(LtCtx& L, const LtPlan& P, int& id, unsigned& tile, unsigned& stages) {
    use(*L.part);
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    size_t wsb = kLtWorkspace;
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb));
    cublasLtMatmulHeuristicResult_t rs[32] = {};
    int returned = 0;
    LT(cublasLtMatmulAlgoGetHeuristic(L.h, P.op, P.la, P.lb, P.ld, P.ld, pref, P.lt_idx < 0 ? 1 : P.lt_count, rs, &returned));
    LT(cublasLtMatmulPreferenceDestroy(pref));
    id = -1; tile = 0; stages = 0;
    if (returned < 1 || returned <= P.lt_idx) return;
    cublasLtMatmulHeuristicResult_t& res = rs[P.lt_idx < 0 ? 0 : P.lt_idx];   // --lt-algo: same index N
    size_t w = 0; uint32_t t = 0, s = 0;
    LT(cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &w));
    LT(cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof t, &w));
    LT(cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &s, sizeof s, &w));
    tile = t; stages = s;
}
