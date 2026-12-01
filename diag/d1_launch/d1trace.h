// d1trace.h (2026-11-30) DIAGNOSTIC: two independent CUPTI routes for every kernel launch, always both on.
//   ACT route: activity records (CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL): name, grid, block, regs, smem, duration, context id.
//   CB  route: driver-API callbacks at cuLaunchKernel(Ex) entry: the same fields from the launch arguments and cuFuncGetAttribute,
//              plus the current context's CUPTI id and its SM count (cuCtxGetDevResource), and whether it is a green context.
// Raw lines (one per record, joined later by correlation id in d1_join.py):
//   ACT corr=<n> call=<i> name=<demangled> grid=x,y,z block=x,y,z regs=n smem_static=b smem_dyn=b dur_ns=n ctx_id=n
//   CB  corr=<n> call=<i> name=<demangled> grid=x,y,z block=x,y,z regs=n smem_static=b smem_dyn=b ctx_id=n ctx_sms=n
//   GREENCTX ctx_id=<n> sms=<n>           (every cuCtxFromGreenCtx, at exit)
//   CUPTI_REFUSED <route> <error string>  (that route is off; the other one still runs)
// Used by d1_launch.cu (stdout, explicit flush per call) and cupti_inject.cu (file, periodic flush).
#pragma once
#include <cuda.h>
#include <cupti.h>
#include <cupti_callbacks.h>   // cupti.h already includes generated_cuda_meta.h (no include guard; do not include again)
#include <cxxabi.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace d1t {
static FILE* out = stdout;
static std::mutex mu;
static volatile int call = -1;   // d1_launch sets it per D1 call; the injection library leaves it at -1 (unknown)
static bool act_on = false, cb_on = false;

static std::string demangle(const char* n) {
    if (!n || !*n) return "?";
    int st = 0; char* d = abi::__cxa_demangle(n, nullptr, nullptr, &st);
    std::string s = (st == 0 && d) ? d : n; free(d);
    for (auto& c : s) if (c == ' ' || c == '\t') c = '_';
    return s;
}
static void line(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void line(const char* fmt, ...) {
    std::lock_guard<std::mutex> l(mu);
    va_list ap; va_start(ap, fmt); vfprintf(out, fmt, ap); va_end(ap); fflush(out);
}
static unsigned ctx_sms(CUcontext c) {
    CUdevResource r; memset(&r, 0, sizeof r);
    return (c && cuCtxGetDevResource(c, &r, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) ? r.sm.smCount : 0;
}

static void CUPTIAPI buf_req(uint8_t** b, size_t* sz, size_t* mx) { *sz = 8 << 20; *b = (uint8_t*)aligned_alloc(8, *sz); *mx = 0; }
static void CUPTIAPI buf_done(CUcontext, uint32_t, uint8_t* b, size_t, size_t valid) {
    CUpti_Activity* r = nullptr;
    while (cuptiActivityGetNextRecord(b, valid, &r) == CUPTI_SUCCESS) {
        if (r->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        // CUpti_ActivityKernel9 is the newest record in the 12.6 headers; newer records keep these leading fields (INFERRED).
        const CUpti_ActivityKernel9* k = (const CUpti_ActivityKernel9*)r;
        line("ACT corr=%u call=%d name=%s grid=%d,%d,%d block=%d,%d,%d regs=%u smem_static=%d smem_dyn=%d dur_ns=%llu ctx_id=%u\n",
             k->correlationId, call, demangle(k->name).c_str(), k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ,
             (unsigned)k->registersPerThread, k->staticSharedMemory, k->dynamicSharedMemory,
             (unsigned long long)(k->end - k->start), k->contextId);
    }
    free(b);
}
static void cb_launch(uint32_t corr, CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned dyn) {
    const char* nm = nullptr; cuFuncGetName(&nm, f);
    int regs = -1, ss = -1;
    cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f); cuFuncGetAttribute(&ss, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f);
    CUcontext c = nullptr; cuCtxGetCurrent(&c); uint32_t id = 0; if (c) cuptiGetContextId(c, &id);
    line("CB corr=%u call=%d name=%s grid=%u,%u,%u block=%u,%u,%u regs=%d smem_static=%d smem_dyn=%u ctx_id=%u ctx_sms=%u\n",
         corr, call, demangle(nm).c_str(), gx, gy, gz, bx, by, bz, regs, ss, dyn, id, ctx_sms(c));
}
static void CUPTIAPI on_cb(void*, CUpti_CallbackDomain dom, CUpti_CallbackId id, const void* data) {
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API) return;
    const CUpti_CallbackData* d = (const CUpti_CallbackData*)data;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuCtxFromGreenCtx) {
        if (d->callbackSite != CUPTI_API_EXIT) return;
        const cuCtxFromGreenCtx_params* p = (const cuCtxFromGreenCtx_params*)d->functionParams;
        if (!p->pContext || !*p->pContext) return;
        uint32_t cid = 0; cuptiGetContextId(*p->pContext, &cid);
        line("GREENCTX ctx_id=%u sms=%u\n", cid, ctx_sms(*p->pContext));
        return;
    }
    if (d->callbackSite != CUPTI_API_ENTER) return;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
        const cuLaunchKernel_params* p = (const cuLaunchKernel_params*)d->functionParams;
        cb_launch(d->correlationId, p->f, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY, p->blockDimZ, p->sharedMemBytes);
    } else if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
        const cuLaunchKernelEx_params* p = (const cuLaunchKernelEx_params*)d->functionParams;
        const CUlaunchConfig* c = p->config;
        cb_launch(d->correlationId, p->f, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX, c->blockDimY, c->blockDimZ, c->sharedMemBytes);
    }
}
static void start() {   // both routes; a refusal is printed and the other route keeps running
    const char* s = nullptr;
    CUptiResult r = cuptiActivityRegisterCallbacks(buf_req, buf_done);
    if (r == CUPTI_SUCCESS) r = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (r == CUPTI_SUCCESS) act_on = true; else { cuptiGetResultString(r, &s); line("CUPTI_REFUSED activity %s\n", s ? s : "?"); }
    CUpti_SubscriberHandle sub;
    CUptiResult r2 = cuptiSubscribe(&sub, (CUpti_CallbackFunc)on_cb, nullptr);
    for (CUpti_CallbackId id : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                                CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                                CUPTI_DRIVER_TRACE_CBID_cuCtxFromGreenCtx})
        if (r2 == CUPTI_SUCCESS) r2 = cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, id);
    if (r2 == CUPTI_SUCCESS) cb_on = true; else { cuptiGetResultString(r2, &s); line("CUPTI_REFUSED callback %s\n", s ? s : "?"); }
    line("TRACE activity=%d callback=%d\n", act_on ? 1 : 0, cb_on ? 1 : 0);
}
static void flush() { if (act_on) cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED); }
}  // namespace d1t
