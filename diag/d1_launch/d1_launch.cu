// d1_launch.cu (2026-11-30) DIAGNOSTIC, outside the harness: which cuBLAS kernel(s) D1 (gateup1) launches, and with what
// launch config, in a plain context and in a 92-SM green context. Both CUPTI routes are on (d1trace.h); d1_join.py judges.
// D1's call and setup are copied from commit 77653ea (reference copies in ref/, extracted with git show 77653ea:src/pairs/...):
//   handle/stream/workspace: blas_77653ea.cuh:217-223 (gx_init)      the call: blas_77653ea.cuh:225-229 (gx_matmul)
//   workspace size:          blas_77653ea.cuh:45 (kLtWorkspace)     shape gateupM: pairs_77653ea.cu:294-299 (M, 28672, 4096)
//   buffer layout:           blas_77653ea.cuh:151-162 (gemm_alloc; one cudaMalloc, A|B|D at 256-B aligned offsets)
//   green split + streams:   ctx_77653ea.cuh:76-89 (make_partitions; D1 runs in partition B = the remainder after A)
// Not copied: the bf16 fill values (k_fill_bf16); buffers are zeroed instead. Math mode and pointer mode are never set in
// 77653ea (cuBLAS defaults); they are not set here either.
// Green mode also retains the primary context only to print its CUPTI id (CTXID lines), so the checker can require that the
// green B id differs from the primary and from A; no work is issued in the primary context.
// Usage: d1_launch --ctx plain|green --sms 92 --calls 10 [--m 1]
#include "d1trace.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

typedef __nv_bfloat16 bf16;
static const size_t kLtWorkspace = (size_t)32 << 20;   // blas_77653ea.cuh:45

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
    fprintf(stderr, "FATAL %s: %s (%s:%d)\n", #x, s_ ? s_ : "?", __FILE__, __LINE__); exit(2); } } while (0)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "FATAL %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "FATAL %s: %s (%s:%d)\n", #x, cublasGetStatusString(s_), __FILE__, __LINE__); exit(2); } } while (0)

static uint32_t cid(CUcontext c) { uint32_t i = 0; cuptiGetContextId(c, &i); return i; }

int main(int argc, char** argv) {
    std::string ctx = "plain"; unsigned sms = 92; int calls = 10, M = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--ctx") ctx = v; else if (a == "--sms") sms = (unsigned)atoi(v.c_str());
        else if (a == "--calls") calls = atoi(v.c_str()); else if (a == "--m") M = atoi(v.c_str());
        else { fprintf(stderr, "usage: d1_launch --ctx plain|green --sms 92 --calls 10 [--m 1]\n"); return 2; }
    }
    if (ctx != "plain" && ctx != "green") { fprintf(stderr, "--ctx must be plain or green\n"); return 2; }
    const int N = 28672, K = 4096;   // gateupM: pairs_77653ea.cu:298 GemmShape{n, m, 28672, 4096}
    const char* cvd = getenv("CUDA_VISIBLE_DEVICES");   // only an 8-hex UUID prefix is printed
    std::string cv = cvd ? cvd : "unset"; if (cv.rfind("GPU-", 0) == 0) cv = cv.substr(4, 8);
    printf("RUN d1_launch ctx=%s shape=gateup%d M=%d N=%d K=%d sms=%u calls=%d CUDA_VISIBLE_DEVICES=%s\n", ctx.c_str(), M, M, N, K, sms, calls, cv.c_str());
    d1t::start();   // before cuInit: CUPTI sees every context as it is created

    CU(cuInit(0));
    CUdevice dev; CU(cuDeviceGet(&dev, 0));
    CUcontext c = nullptr, prim = nullptr; CUstream st = nullptr;
    CU(cuDevicePrimaryCtxRetain(&prim, dev));
    if (ctx == "plain") {
        c = prim; CU(cuCtxSetCurrent(c));
        CU(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
        d1t::line("CTXID kind=primary ctx_id=%u sms=%u\n", cid(c), d1t::ctx_sms(c));
    } else {
        // ===== copy of ctx_77653ea.cuh:77-89 (split, descs, green contexts, streams), A = dev SMs - --sms, B = remainder =====
        CUdevResource all, grp, rem; unsigned ng = 1;
        CU(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
        const unsigned smA = all.sm.smCount - sms;
        CU(cuDevSmResourceSplitByCount(&grp, &ng, &all, &rem, 0, (unsigned)smA));
        printf("  device SMs %u  -> A %u SMs (groups %u), B (remainder) %u SMs\n", all.sm.smCount, grp.sm.smCount, ng, rem.sm.smCount);
        CUdevResourceDesc dA, dB;
        CU(cuDevResourceGenerateDesc(&dA, &grp, 1));
        CU(cuDevResourceGenerateDesc(&dB, &rem, 1));
        CUgreenCtx gA, gB;
        CU(cuGreenCtxCreate(&gA, dA, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CU(cuGreenCtxCreate(&gB, dB, dev, CU_GREEN_CTX_DEFAULT_STREAM));
        CUcontext cA, cB; CU(cuCtxFromGreenCtx(&cA, gA)); CU(cuCtxFromGreenCtx(&cB, gB));
        CUstream sA, sB;
        CU(cuGreenCtxStreamCreate(&sA, gA, CU_STREAM_NON_BLOCKING, 0));
        CU(cuGreenCtxStreamCreate(&sB, gB, CU_STREAM_NON_BLOCKING, 0));
        // ===== end copy =====
        c = cB; st = sB; CU(cuCtxSetCurrent(c));
        d1t::line("CTXID kind=primary ctx_id=%u sms=%u\n", cid(prim), d1t::ctx_sms(prim));
        d1t::line("CTXID kind=greenA ctx_id=%u sms=%u\n", cid(cA), d1t::ctx_sms(cA));
        d1t::line("CTXID kind=greenB ctx_id=%u sms=%u\n", cid(cB), d1t::ctx_sms(cB));
    }

    // gemm_alloc layout (blas_77653ea.cuh:153-158); zero fill instead of k_fill_bf16
    const size_t na = (size_t)K * M, nb = (size_t)K * N, nd = (size_t)M * N;
    auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
    const size_t oa = 0, ob = al(na * 2), od = ob + al(nb * 2), bytes = od + al(nd * 2);
    char* base = nullptr; CK(cudaMalloc((void**)&base, bytes));
    bf16 *A = (bf16*)(base + oa), *B = (bf16*)(base + ob), *D = (bf16*)(base + od);
    CK(cudaMemsetAsync(base, 0, bytes, (cudaStream_t)st));
    // gx_init (blas_77653ea.cuh:217-223)
    cublasHandle_t h; void* ws = nullptr;
    CB(cublasCreate(&h));
    CB(cublasSetStream(h, (cudaStream_t)st));
    CK(cudaMalloc(&ws, kLtWorkspace));
    CB(cublasSetWorkspace(h, ws, kLtWorkspace));
    CU(cuStreamSynchronize(st));
    d1t::call = -1; d1t::flush();   // setup records (if any) carry call=-1

    for (int i = 0; i < calls; ++i) {
        d1t::call = i;
        // gx_matmul (blas_77653ea.cuh:226-228), verbatim
        const float alpha = 1.0f, beta = 0.0f;
        CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, K, A, CUDA_R_16BF, K,
                        &beta, D, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        CU(cuStreamSynchronize(st));
        d1t::flush();   // forced flush: this call's ACT records are delivered now, still tagged call=i
    }
    d1t::line("DONE calls=%d\n", calls);
    return 0;
}
