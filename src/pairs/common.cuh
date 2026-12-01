// common.cuh -- error and assert plumbing shared by every pairs header.
// Every CU/CUDA/cuBLASLt return value goes through CU / CK / LT: a failure appends one
// "FAIL <api> ..." line to asserts.txt and exits 4. pairs_assert() appends one PASS/FAIL line
// per assert; any FAIL makes the process exit 3 at the end (pairs_assert_fatal exits 3 at once).
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <mutex>
#include <atomic>

namespace perr {
inline std::string& asserts_path() { static std::string p; return p; }
inline std::mutex& mu() { static std::mutex m; return m; }
inline std::atomic<int>& n_fail() { static std::atomic<int> n{0}; return n; }
inline std::atomic<int>& n_pass() { static std::atomic<int> n{0}; return n; }
// Best-effort cleanup run once before an error exit (persistence reset in every context).
inline void (*&exit_hook())() { static void (*h)() = nullptr; return h; }
inline std::atomic<bool>& exiting() { static std::atomic<bool> b{false}; return b; }

inline void write_line(const std::string& s) {
    std::lock_guard<std::mutex> g(mu());
    fprintf(stdout, "%s\n", s.c_str());
    fflush(stdout);
    if (!asserts_path().empty()) {
        FILE* f = fopen(asserts_path().c_str(), "a");
        if (f) { fprintf(f, "%s\n", s.c_str()); fclose(f); }
    }
}

[[noreturn]] inline void die(int code) {
    if (!exiting().exchange(true) && exit_hook()) exit_hook()();
    fflush(stdout);
    std::_Exit(code);
}

[[noreturn]] inline void fatal(const char* api, const char* expr, const char* msg, const char* file, int line) {
    char buf[1024];
    snprintf(buf, sizeof buf, "FAIL %s %s:%d %s -> %s", api, file, line, expr, msg ? msg : "?");
    write_line(buf);
    die(4);
}
}  // namespace perr

inline bool pairs_assert(const std::string& name, bool ok, const std::string& detail) {
    perr::write_line(std::string(ok ? "PASS " : "FAIL ") + name + (detail.empty() ? "" : " " + detail));
    if (ok) ++perr::n_pass(); else ++perr::n_fail();
    return ok;
}
// An assert whose failure makes the rest of the process meaningless: exit 3 immediately.
inline void pairs_assert_fatal(const std::string& name, bool ok, const std::string& detail) {
    if (!pairs_assert(name, ok, detail)) perr::die(3);
}
// Descriptive record (not an assert): goes to asserts.txt with an INFO prefix.
inline void pairs_info(const std::string& name, const std::string& detail) {
    perr::write_line("INFO " + name + " " + detail);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    perr::fatal("CUDA", #x, cudaGetErrorString(e_), __FILE__, __LINE__); } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; \
    cuGetErrorString(r_, &s_); perr::fatal("CU", #x, s_, __FILE__, __LINE__); } } while (0)
