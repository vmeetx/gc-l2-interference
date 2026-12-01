// cupti_inject.cu (2026-11-30) DIAGNOSTIC: CUPTI injection library for the UNCHANGED harness binary (ground truth).
// Loaded by the CUDA driver through CUDA_INJECTION64_PATH=<this .so>; the driver calls InitializeInjection() at cuInit.
// Both routes of d1trace.h, written to $D1TRACE_OUT (default d1trace_inject.txt). The harness exits through std::_Exit,
// which skips atexit, so activity records are flushed every 50 ms (cuptiActivityFlushPeriod); records still buffered at
// _Exit are lost, and d1_join.py allows CB-without-ACT only after the last ACT correlation id (the lost tail), counted.
// Build: nvcc -O2 -std=c++17 -Xcompiler -fPIC -shared cupti_inject.cu -o cupti_inject.so -lcuda -lcupti
#include "d1trace.h"

extern "C" int InitializeInjection(void) {
    static bool done = false;
    if (done) return 1;
    done = true;
    const char* p = getenv("D1TRACE_OUT");
    FILE* f = fopen(p && *p ? p : "d1trace_inject.txt", "w");
    if (f) d1t::out = f;
    d1t::line("RUN cupti_inject pid_hidden\n");
    d1t::start();
    if (d1t::act_on) cuptiActivityFlushPeriod(50);
    return 1;
}
