// pairs.cu -- PAIRS1 harness (prereg docs/prereg/PAIRS1_2026-11-05.md: card c1ac7ba, amendments a8f7e06,
// 2383da9, efa806c, c558c60, 104829f, ba4deb4, b8ca746, 6c2267c, cbcf3ba, c0a49bf; c0a49bf binding). One process = one cell. Vocabulary: hp = timed latency-sensitive workload in
// partition A; be = best-effort co-runner in partition B; sampler = r7.2 k_concurrent_hops over its
// own 20 MiB buffer in A; residency_check = after be stops, the sampler times 4000 lines of its own
// buffer its timed walk never touched (miss = > 540 cycles); matched pair = small/large streaming be
// with equal rate; slowdown = median(co)/median(solo) - 1 per process.
// Build: nvcc -O2 -arch=sm_90 -std=c++17 src/pairs/pairs.cu -o build/pairs/pairs_sm90 -lcuda -lcublasLt -lcublas
// Exit codes: 0 ok, 2 usage / --out exists, 3 assert FAIL (asserts.txt), 4 CUDA/CU/cuBLASLt error.
#include "blas.cuh"
#include "twin.cuh"   // MECH Step 2: read-kernel template (twin gemv / stream), launched as a cuBLAS be
#include "kernels_new.cuh"
#include "checks_t.cuh"   // T1-T4 build: clock spin, NaN, UUID, stop-scope verdicts
#include <thread>
#include <chrono>
#include <random>
#include <fstream>
#include <sstream>
#include <ctime>
#include <cerrno>
#include <climits>
#include <csignal>
#include <sys/stat.h>
#include <unistd.h>

// =============================================================================================
// globals
// =============================================================================================
static const char* kPreregBinding = "c0a49bf";   // amendment 4c note (binding)
static const char* kPreregAmend4c = "cbcf3ba";
static const char* kPreregAmend4b16a = "6c2267c";
static const char* kPreregAmend4bc = "b8ca746";
static const char* kPreregAmend4b = "ba4deb4";
static const char* kPreregAmend4 = "104829f";
static const char* kPreregAmend3b = "c558c60";
static const char* kPreregAmend3 = "efa806c";
static const char* kPreregAmend2 = "2383da9";
static const char* kPreregAmend1 = "a8f7e06";
static const char* kPreregCard = "c1ac7ba";
static const uint32_t kMissCyc = 540;          // hit/miss threshold (cycles), card section 2
static const uint32_t kResLines = 4000;        // residency_check lines
static const u64 kDutyPeriodNs = 200000;       // duty-cycle period, amendment 1 10c
static const int kLaunchesPerBlock = 20;
static const int kMaxBurst = 4000;   // --clk-burst upper bound (T1); per-launch device buffers are sized to it
static const uint32_t kFmaIters = 10000;        // SST F3: = rev17w_r7_2.cu:109
static uint32_t g_fma_iters = kFmaIters;        // --fma-iters N (CONFIRM; default kFmaIters)

struct Glob {
    std::map<std::string, std::string> kv;
    std::string argline, mode, out, cell;
    bool tiny = false;
    int reps = 0, split_a = 40;
    Partitions P;
    Mapped M;
    CUstream B2 = nullptr;                      // second stream in B (onset / chase release stamps)
    CUstream A2 = nullptr;                      // T1: second stream in A (clock spin DURING the hp block)
    LtCtx ltA, ltB, ltALL;
    bool ltA_init = false, ltB_init = false, ltALL_init = false;
    unsigned gridA_stream = 0, gridB_stream = 0, gridA_copy = 0, gridA_warm = 0, gridA_occupy = 0, gridB_occupy = 0;
    size_t persist_max = 0, window_max = 0, l2_bytes = 0;
    double cpn_start = 0, cpn_end = 0;           // SM cycles per globaltimer ns
    FILE* res = nullptr;
    FILE* samples = nullptr;
};
static Glob g;

template <class T> static T* dA(volatile T* f) { return g.M.dev(g.P.A, f); }
template <class T> static T* dB(volatile T* f) { return g.M.dev(g.P.B, f); }

static u64 now_ns() {
    timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec;
}
static double mono_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] static void usage(const std::string& msg) {
    fprintf(stderr, "pairs: usage error: %s\n", msg.c_str());
    fprintf(stderr, "  pairs --mode M --out DIR --binhash H16 [--reps N] [--tiny] [--split-a N] [--cell NAME]\n"
                    "        [--hp copy8|copy12|copy16|gemm512] [--be NAME] [--duty 25|50|100]\n"
                    "        [--persist off|real|placebo] [--P MiB] [--pair pair.json] [--blas gemmex|lt]\n"
                    "        [--be-window off|streaming]   (see src/pairs/README.md)\n");
    if (!perr::asserts_path().empty()) perr::write_line("FAIL USAGE " + msg);
    // persistence reset in every context that exists (best effort; no-op before the partitions are made)
    if (!perr::exiting().exchange(true) && perr::exit_hook()) perr::exit_hook()();
    std::_Exit(2);
}
// SIGTERM / SIGINT (runner timeout, scheduler kill): the handler only records the signal; check_signal()
// at safe points (between blocks, reps, measurements, inside host waits) does the cleanup on the normal path.
static volatile sig_atomic_t g_sig = 0;
static void on_signal(int sig) { g_sig = sig; }

static std::string arg(const std::string& k, const std::string& def = "") {
    auto it = g.kv.find(k);
    return it == g.kv.end() ? def : it->second;
}
static bool has(const std::string& k) { return g.kv.count(k) != 0; }
static bool plant_is(const char* x) { return has("plant") && arg("plant") == x; }   // T-build smoke plants

// ---- small stats ------------------------------------------------------------------------------
static double median(std::vector<double> v) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double pctile(std::vector<double> v, double p) {          // nearest rank
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    size_t r = (size_t)std::ceil(p * v.size());
    if (r < 1) r = 1;
    if (r > v.size()) r = v.size();
    return v[r - 1];
}
static double ks_distance(std::vector<uint32_t> a, std::vector<uint32_t> b) {
    if (a.empty() || b.empty()) return NAN;
    std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
    size_t i = 0, j = 0; double d = 0;
    while (i < a.size() && j < b.size()) {
        uint32_t x = std::min(a[i], b[j]);
        while (i < a.size() && a[i] <= x) ++i;
        while (j < b.size() && b[j] <= x) ++j;
        d = std::max(d, std::fabs((double)i / a.size() - (double)j / b.size()));
    }
    return d;
}
static double overlap_frac(u64 a0, u64 a1, u64 b0, u64 b1) {
    if (a1 <= a0) return 0.0;
    u64 lo = std::max(a0, b0), hi = std::min(a1, b1);
    return hi > lo ? (double)(hi - lo) / (double)(a1 - a0) : 0.0;
}
static double miss_share(const std::vector<uint32_t>& lat) {
    if (lat.empty()) return NAN;
    size_t m = 0; for (uint32_t x : lat) m += x > kMissCyc;
    return (double)m / lat.size();
}
static void hit_stats(const std::vector<uint32_t>& lat, double& med, double& p90) {
    std::vector<double> h; for (uint32_t x : lat) if (x <= kMissCyc) h.push_back(x);
    med = median(h); p90 = pctile(h, 0.90);
}

// ---- JSON (meta.json, pair.json) --------------------------------------------------------------
static std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}
static std::string jnum(double x) {
    if (!std::isfinite(x)) return "null";
    char b[64]; snprintf(b, sizeof b, "%.9g", x); return b;
}
static std::string jint(long long x) { return std::to_string(x); }
static std::string jarr(const std::vector<unsigned>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + std::to_string(v[i]);
    return o + "]";
}
static std::vector<std::pair<std::string, std::string>> g_meta;
static std::mutex g_meta_mu;
static void meta(const std::string& k, const std::string& raw) {
    std::lock_guard<std::mutex> l(g_meta_mu);
    for (auto& kv : g_meta) if (kv.first == k) { kv.second = raw; return; }
    g_meta.push_back({k, raw});
}
static void write_meta() {
    if (g.out.empty()) return;
    std::string lt = "{";
    bool first = true;
    for (auto& kv : lt_plans()) {
        const LtPlan& p = kv.second;
        char b[512];
        snprintf(b, sizeof b, "%s%s:{\"M\":%d,\"N\":%d,\"K\":%d,\"algo_id\":%d,\"tile\":%u,\"stages\":%u,"
                 "\"ws_bytes\":%zu,\"max_rel_err\":%s}", first ? "" : ",", jstr(kv.first).c_str(),
                 p.sh.M, p.sh.N, p.sh.K, p.algo_id, p.tile, p.stages, p.ws_needed, jnum(p.max_rel_err).c_str());
        lt += b; first = false;
        if (!p.cfg.empty()) { lt.pop_back(); lt += "," + p.cfg + "}"; }   // --lt-algo: candidate config
    }
    lt += "}";
    meta("cublaslt_plans", lt);
    meta("cublaslt_algo_mismatch", jint(lt_algo_mismatch().load()));
    meta("asserts_pass", jint(perr::n_pass().load()));
    meta("asserts_fail", jint(perr::n_fail().load()));
    std::lock_guard<std::mutex> l(g_meta_mu);
    std::string path = g.out + "/meta.json";
    FILE* f = fopen(path.c_str(), "w");
    if (!f) return;
    fprintf(f, "{\n");
    for (size_t i = 0; i < g_meta.size(); ++i)
        fprintf(f, "  %s: %s%s\n", jstr(g_meta[i].first).c_str(), g_meta[i].second.c_str(), i + 1 < g_meta.size() ? "," : "");
    fprintf(f, "}\n");
    fclose(f);
}
static std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::stringstream ss; ss << f.rdbuf(); return ss.str();
}
static bool json_num(const std::string& t, const std::string& key, double& v) {
    size_t p = t.find("\"" + key + "\"");
    if (p == std::string::npos) return false;
    p = t.find(':', p);
    if (p == std::string::npos) return false;
    const char* s = t.c_str() + p + 1;
    char* e = nullptr;
    v = strtod(s, &e);
    return e != s;
}
static bool json_true(const std::string& t, const std::string& key) {
    size_t p = t.find("\"" + key + "\"");
    if (p == std::string::npos) return false;
    p = t.find(':', p);
    if (p == std::string::npos) return false;
    size_t q = t.find_first_not_of(" \t\r\n", p + 1);
    return q != std::string::npos && t.compare(q, 4, "true") == 0;
}

// ---- results.csv / samples.csv ----------------------------------------------------------------
// Units are in the column names: _ms milliseconds (cudaEvent), _gbps 1e9 bytes/s, _cyc SM clock64
// cycles, _ns globaltimer ns (absolute), _MiB 2^20 bytes, duty_pct percent; overlap, miss_frac,
// inwin_miss_share, slowdown, hit_ratio are dimensionless fractions.
static const std::vector<std::string> kCols = {
    "cell", "mode", "block", "phase", "hp", "be", "duty_pct", "split_a", "n_launch",
    "hp_ms_median", "hp_ms_min", "hp_ms_max", "slowdown", "be_gbps", "be_count", "overlap",
    "miss_frac", "hit_med_cyc", "hit_p90_cyc", "inwin_miss_share", "n_inwin", "n_hops", "walk_ns", "smid",
    "persist", "P_set_MiB", "P_readback_A_MiB", "P_readback_B_MiB", "hit_ratio", "throttle_cyc", "S_MiB",
    "t_be_start_ns", "t_be_stop_ns", "t_hp_start_ns", "t_hp_stop_ns", "sm_cyc_per_ns", "be_window", "be_after_walk", "gemms_overlapping_span", "be_busy_frac", "be_valid", "be_gemms_per_s",
    "duty_on_frac", "duty_period_us", "stamps", "page_tail_frac", "page_lat_med_cyc", "sm_cyc_per_ns_B", "hp_ms_clockcorr",
    "slowdown_clockcorr", "clock_ratio_A", "clock_ratio_B", "probeB_t0_ns", "probeB_t1_ns", "probeB_cover", "note",
    "stop_lat_ns",
    "hp_rotate_b", "warmup_s", "page_lat_med_ns", "persist_buf", "a_state", "be_call_ms",
    "mapped_stop_reads", "clkA_spin_cpn", "clkA_spin_min", "clkA_spin_cover", "clkA_spin_n", "clkA_spin_smid", "mono_hp_start_ns"};   // T1-T4: appended   // PAIRS2 pilot: appended   // SST F4: appended after note so existing columns keep their positions
struct Row {
    std::map<std::string, std::string> v;
    Row& s(const std::string& k, const std::string& x) { v[k] = x; return *this; }
    Row& d(const std::string& k, double x) {
        if (!std::isfinite(x)) { v[k] = ""; return *this; }
        char b[64]; snprintf(b, sizeof b, "%.6g", x); v[k] = b; return *this;
    }
    Row& i(const std::string& k, long long x) { v[k] = std::to_string(x); return *this; }
    Row& u(const std::string& k, u64 x) { v[k] = std::to_string(x); return *this; }
};
static Row g_base;
static void emit(const Row& r) {
    Row m = g_base;
    for (auto& kv : r.v) {
        if (std::find(kCols.begin(), kCols.end(), kv.first) == kCols.end())
            pairs_assert_fatal("RESULTS_COLUMN", false, "unknown column " + kv.first);
        m.v[kv.first] = kv.second;
    }
    std::string line;
    for (size_t c = 0; c < kCols.size(); ++c) {
        std::string x = m.v.count(kCols[c]) ? m.v[kCols[c]] : "";
        for (char& ch : x) if (ch == ',' || ch == '\n') ch = ';';
        line += (c ? "," : "") + x;
    }
    fprintf(g.res, "%s\n", line.c_str());
    fflush(g.res);
}

// =============================================================================================
// sizes (real and --tiny; tiny keeps every buffer <= 1 MiB)
// =============================================================================================
static const size_t MiB = (size_t)1 << 20;
static size_t stream_bytes(double S) {           // streamS / chaseS / matched pair footprint
    if (g.tiny) return std::min((size_t)(S * 16384.0) / kTileBytes * kTileBytes, MiB);
    return (size_t)(S * (double)MiB) / kTileBytes * kTileBytes;
}
static size_t copy_bytes(int N) {                 // copyN: N MB (1e6 bytes) per array
    return g.tiny ? (size_t)N * 32768 : (size_t)N * 1000000 / 16 * 16;
}
static size_t sampler_bytes() { return g.tiny ? MiB : 20 * MiB; }
static uint32_t sampler_hops() { return g.tiny ? 1000u : 20000u; }
static double meas_ms() { return g.tiny ? 10.0 : 50.0; }

static bool parse_suffix(const std::string& s, const std::string& pre, double& v) {
    if (s.compare(0, pre.size(), pre) != 0 || s.size() == pre.size()) return false;
    char* e = nullptr;
    v = strtod(s.c_str() + pre.size(), &e);
    return *e == 0 && v > 0;
}
static bool gemm_named(const std::string& n, GemmShape& sh) {
    const bool t = g.tiny;
    double M = 0;
    if (n == "gemm512") { sh = t ? GemmShape{n, 64, 256, 256} : GemmShape{n, 512, 4096, 4096}; return true; }
    // vLLM fused Llama-3-8B layers (amendment 2 section 12); weight W stored [N,K], out = x @ W^T.
    if (n == "gemm4096") { sh = t ? GemmShape{n, 256, 256, 256} : GemmShape{n, 4096, 4096, 4096}; return true; }   // o at 4096 tokens
    if (n == "prefill_gateup") { sh = t ? GemmShape{n, 256, 512, 256} : GemmShape{n, 4096, 28672, 4096}; return true; }
    if (n == "prefill_down") { sh = t ? GemmShape{n, 256, 256, 512} : GemmShape{n, 4096, 4096, 14336}; return true; }   // CONFIRM shape 2
    if (n == "gemm8192") { sh = t ? GemmShape{n, 512, 512, 512} : GemmShape{n, 8192, 8192, 8192}; return true; }
    const bool gu = parse_suffix(n, "gateup", M), dn = !gu && parse_suffix(n, "down", M);
    if (gu || dn) {
        int m = (int)M;
        if ((double)m != M || (m != 1 && m != 4 && m != 8 && m != 16 && m != 64 && m != 256)) return false;   // T3: M=8 added
        if (gu) sh = t ? GemmShape{n, m, 512, 256} : GemmShape{n, m, 28672, 4096};    // gate_up K=4096 N=28672
        else    sh = t ? GemmShape{n, m, 256, 512} : GemmShape{n, m, 4096, 14336};    // down K=14336 N=4096
        return true;
    }
    return false;
}
static bool is_twin(const std::string& n) { return n == "twin_gemv" || n == "twin_stream"; }
static TwinP twin_args(const std::string& n) {
    TwinP t; t.mode = n == "twin_stream" ? 1 : 0;
    t.vec = std::stoi(arg("tw-vec", "16")); t.u = std::stoi(arg("tw-unroll", "4"));
    t.c = std::stoi(arg("tw-ctas-sm", "2")); t.t = std::stoi(arg("tw-threads", "256")); t.grid = std::stoi(arg("tw-grid", "0"));
    return t;
}
static bool is_be_gemm(const std::string& n) {
    GemmShape s;
    return n != "gemm512" && n != "gemm8192" && gemm_named(n, s);
}

// =============================================================================================
// contexts, persistence, cleanup
// =============================================================================================
static std::vector<Part*> parts() {
    std::vector<Part*> v{&g.P.A, &g.P.B};
    if (g.P.have_all) v.push_back(&g.P.ALL);
    return v;
}
static void persist_reset_all(const char* tag) {
    for (Part* p : parts()) persist_reset(*p);
    std::string d;
    for (Part* p : parts()) d += p->name + "=" + std::to_string(persist_readback(*p)) + " ";
    pairs_info(std::string("PERSIST_RESET_") + tag, d);
}
static void exit_hook_fn() {        // error path: best effort, raw calls (no CK recursion)
    for (Part* p : parts()) {
        if (!p->ctx) continue;
        if (cuCtxSetCurrent(p->ctx) != CUDA_SUCCESS) continue;
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaCtxResetPersistingL2Cache();
    }
    meta("exit_path", jstr("error"));
    write_meta();
}
static LtCtx& lt_for(Part& p) {
    if (&p == &g.P.A) { if (!g.ltA_init) { lt_init(g.ltA, p); g.ltA_init = true; } return g.ltA; }
    if (&p == &g.P.B) { if (!g.ltB_init) { lt_init(g.ltB, p); g.ltB_init = true; } return g.ltB; }
    if (!g.ltALL_init) { lt_init(g.ltALL, p); g.ltALL_init = true; } return g.ltALL;
}

// ---- cuBLAS dispatch: --blas gemmex (default; PyTorch's cublasGemmEx call) | lt (cuBLASLt) ----
static bool g_lt = false;
static GxCtx g_gx[3];
static bool g_gx_init[3] = {false, false, false};
static GxCtx& gx_for(Part& p) {
    const int i = &p == &g.P.A ? 0 : (&p == &g.P.B ? 1 : 2);
    if (!g_gx_init[i]) { gx_init(g_gx[i], p); g_gx_init[i] = true; }
    return g_gx[i];
}
static int g_lt_algo = -1, g_lt_count = 8;   // --lt-count K (BE plan, <= 32)
static int g_lt_algo_unused_ = 0;   // --lt-algo N (tuner G1): BE GEMM only, cuBLASLt heuristic candidate N; -1 = off
struct GemmW { GemmShape sh; GemmBufs gb; Part* part = nullptr; LtPlan* plan = nullptr; double err = NAN; bool lt_be = false;
               TwinP tw; float* tw_y = nullptr; uint32_t* tw_ck = nullptr; unsigned tw_grid = 0; size_t tw_smem = 0; };   // tw.mode >= 0: twin
static std::string g_gemm_meta;      // one JSON object per GEMM set up in this process
static std::map<std::string, Part*> g_plan_part;   // --blas lt: the context whose handle picked each plan
static void twin_setup(GemmW& w);
static std::string g_twin_res = "null";   // measured residency of the twin launch config (info only)
static std::string twin_desc(const TwinP& t) {
    return std::string("mode=") + (t.mode ? "stream" : "gemv") + " vec=" + std::to_string(t.vec) + " unroll=" + std::to_string(t.u) +
           (t.grid ? " grid=" + std::to_string(t.grid) : " ctas_per_sm=" + std::to_string(t.c)) + " threads=" + std::to_string(t.t) +
           (t.grid ? "" : " bif_per_sm=" + std::to_string(twin_bif_per_sm(t))) +
           (twin_bif_upper_bound(t.vec, t.u, t.mode) ? " bif_formula=upper_bound" : " bif_formula=exact");
}
static void gemm_setup(GemmW& w, Part& p, const GemmShape& sh) {
    w.sh = sh; w.part = &p;
    gemm_alloc(w.gb, p, sh);   // twin: the same allocator, sizes and fill as the cuBLAS be (same-shape allocation)
    if (w.tw.mode >= 0) twin_setup(w);
    else if (g_lt || w.lt_be) {
        LtCtx& L = lt_for(p);
        const int idx = w.lt_be ? g_lt_algo : -1;
        if (!g_plan_part.count(lt_key(sh, idx))) g_plan_part[lt_key(sh, idx)] = &p;
        w.plan = &lt_plan(L, sh, idx, g_lt_count); w.err = lt_check(L, *w.plan, w.gb);
    }
    else w.err = gx_check(gx_for(p), w.gb);
    g_gemm_meta += std::string(g_gemm_meta.empty() ? "" : ",") + "{\"name\":" + jstr(sh.name) + ",\"part\":" + jstr(p.name) +
        ",\"M\":" + jint(sh.M) + ",\"N\":" + jint(sh.N) + ",\"K\":" + jint(sh.K) + ",\"weight_bytes\":" +
        jint((long long)sh.K * sh.N * 2) + ",\"weight_addr\":" + jstr(std::to_string((unsigned long long)(uintptr_t)w.gb.B)) +
        ",\"path\":" + jstr(w.tw.mode >= 0 ? (w.tw.mode ? "twin_stream" : "twin_gemv") : g_lt || w.lt_be ? "cublasLt" : "cublasGemmEx") +
        (w.tw.mode >= 0 ? ",\"twin\":" + jstr(twin_desc(w.tw)) + ",\"twin_grid\":" + jint(w.tw_grid) +
            ",\"twin_bif_total\":" + jint((long long)w.tw_grid * w.tw.t * w.tw.u * w.tw.vec) +
            ",\"bif_formula\":" + jstr(twin_bif_upper_bound(w.tw.vec, w.tw.u, w.tw.mode) ? "upper_bound (consumer before the U-th weight LDG in SASS; known 2026-11-29)" : "exact") +
            ",\"twin_residency\":" + g_twin_res :
         ",\"algo\":" + (g_lt || w.lt_be ? jint(w.plan->algo_id) : jstr("CUBLAS_GEMM_DEFAULT (chosen inside cuBLAS; not observable)"))) +
        ",\"cpu_ref_max_rel_err\":" + jnum(w.err) +
        ",\"grid\":\"not observable (cuBLAS-internal launch; needs CUPTI)\",\"cta0_smid\":\"not observable\"}";
    meta("gemms", "[" + g_gemm_meta + "]");
}
static void gemm_run(GemmW& w) {
    Part& p = *w.part;
    if (w.tw.mode >= 0) {
        TwinFn f = twin_fn(w.tw.vec, w.tw.u, w.tw.mode);
        LAUNCH(p, f<<<w.tw_grid, w.tw.t, w.tw_smem, p.s()>>>(w.gb.B, w.gb.A, w.tw_y, w.tw_ck, w.sh.N, w.sh.K, nullptr));
    } else if (g_lt || w.lt_be) lt_matmul(lt_for(p), *w.plan, w.gb.A, w.gb.B, w.gb.D, p.s());
    else gx_matmul(gx_for(p), w.sh, w.gb.A, w.gb.B, w.gb.D);
}
// Twin correctness, once per process after allocation (fatal on failure, PASS line carries the parameter set):
// gemv: 64 sampled rows vs a double-precision CPU dot product of the bf16-rounded fill values (blas.cuh fill_val),
// rel = |y - ref| / max(|ref|, rms(ref)), PASS iff max rel < 1e-3. stream: device XOR of every weight word vs host XOR.
static void twin_setup(GemmW& w) {
    Part& p = *w.part;
    use(p);
    const int N = w.sh.N, K = w.sh.K;
    const std::string pe = twin_param_error(w.tw, K);
    pairs_assert_fatal("TWIN_PARAMS", pe.empty(), pe.empty() ? twin_desc(w.tw) : pe);
    TwinFn f = twin_fn(w.tw.vec, w.tw.u, w.tw.mode);
    w.tw_smem = w.tw.mode == 0 ? (size_t)K * sizeof(float) : 0;
    if (w.tw_smem > 48 * 1024) CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w.tw_smem));
    int nb = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, f, w.tw.t, w.tw_smem));
    w.tw_grid = w.tw.grid > 0 ? (unsigned)w.tw.grid : (unsigned)w.tw.c * p.actual;
    const unsigned need = (w.tw_grid + p.actual - 1) / p.actual;   // CTAs per SM for the whole grid to be co-resident
    pairs_assert_fatal("TWIN_OCC", nb >= (int)need, "computed resident CTAs per SM " + std::to_string(nb) + " < needed " + std::to_string(need) + " (" + twin_desc(w.tw) + ")");
    CK(cudaMalloc((void**)&w.tw_y, (size_t)N * sizeof(float)));
    CK(cudaMalloc((void**)&w.tw_ck, sizeof(uint32_t)));
    CK(cudaMemsetAsync(w.tw_ck, 0, sizeof(uint32_t), p.s()));
    gemm_run(w);
    CU(cuStreamSynchronize(p.st));
    {   // measured residency (info only): one extra launch with the CTA record; per SM: CTAs and max concurrently running CTAs
        unsigned long long* rec = nullptr;
        CK(cudaMalloc((void**)&rec, (size_t)w.tw_grid * 3 * sizeof(unsigned long long)));
        LAUNCH(p, f<<<w.tw_grid, w.tw.t, w.tw_smem, p.s()>>>(w.gb.B, w.gb.A, w.tw_y, w.tw_ck, w.sh.N, w.sh.K, rec));
        CU(cuStreamSynchronize(p.st));
        std::vector<unsigned long long> h((size_t)w.tw_grid * 3);
        CK(cudaMemcpy(h.data(), rec, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CK(cudaFree(rec));
        CK(cudaMemsetAsync(w.tw_ck, 0, sizeof(uint32_t), p.s()));
        gemm_run(w);   // fresh single pass for the correctness check below (the record launch XORed the checksum again)
        CU(cuStreamSynchronize(p.st));
        std::map<unsigned, std::vector<std::pair<unsigned long long, int>>> ev;   // smid -> (time, +1 start / -1 end)
        for (unsigned b = 0; b < w.tw_grid; ++b) { ev[(unsigned)h[3 * b]].push_back({h[3 * b + 1], 1}); ev[(unsigned)h[3 * b]].push_back({h[3 * b + 2], -1}); }
        int cmin = INT_MAX, cmax = 0, kmin = INT_MAX, kmax = 0;
        for (auto& e : ev) {
            std::sort(e.second.begin(), e.second.end(), [](const std::pair<unsigned long long, int>& a, const std::pair<unsigned long long, int>& b2) {
                return a.first != b2.first ? a.first < b2.first : a.second < b2.second; });   // ends before starts at equal times
            int cur = 0, mx = 0; for (auto& q : e.second) { cur += q.second; mx = std::max(mx, cur); }
            const int n = (int)e.second.size() / 2;
            cmin = std::min(cmin, n); cmax = std::max(cmax, n); kmin = std::min(kmin, mx); kmax = std::max(kmax, mx);
        }
        g_twin_res = "{\"grid\":" + jint(w.tw_grid) + ",\"sms_used\":" + jint((long long)ev.size()) + ",\"sms_in_context\":" + jint(p.actual) +
                     ",\"ctas_per_sm_min\":" + jint(cmin) + ",\"ctas_per_sm_max\":" + jint(cmax) +
                     ",\"max_concurrent_per_sm_min\":" + jint(kmin) + ",\"max_concurrent_per_sm_max\":" + jint(kmax) +
                     ",\"computed_occupancy\":" + jint(nb) + ",\"note\":\"from %smid and globaltimer per CTA, one setup launch; info only\"}";
        pairs_info("TWIN_RESIDENCY", g_twin_res);
    }
    if (w.tw.mode == 0) {
        std::vector<float> y(N);
        CK(cudaMemcpy(y.data(), w.tw_y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        auto bf = [](float v) { return (double)__bfloat162float(__float2bfloat16(v)); };
        std::vector<double> ref(64), got(64);
        double ss = 0;
        for (int i = 0; i < 64; ++i) {
            const size_t n = (size_t)i * (size_t)(N - 1) / 63;
            double a = 0;
            for (int k = 0; k < K; ++k) a += bf(fill_val((size_t)k, w.gb.saltA)) * bf(fill_val((size_t)k + n * (size_t)K, w.gb.saltB));
            ref[i] = a; got[i] = y[n]; ss += a * a;
        }
        const double rms = std::sqrt(ss / 64);
        double mx = 0;
        for (int i = 0; i < 64; ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]) / std::max(std::fabs(ref[i]), rms));
        w.err = mx;
        pairs_assert_fatal("TWIN_CPU_REF", std::isfinite(mx) && mx < 1e-3, twin_desc(w.tw) + " rows=64 max_rel=" + std::to_string(mx));
    } else {
        const size_t nw = (size_t)N * K / 2;
        std::vector<uint32_t> h(nw);
        CK(cudaMemcpy(h.data(), w.gb.B, nw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t x = 0, d = 0;
        for (size_t i = 0; i < nw; ++i) x ^= h[i];
        CK(cudaMemcpy(&d, w.tw_ck, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        w.err = d == x ? 0.0 : 1.0;
        char b[64]; snprintf(b, sizeof b, " device=0x%08x host=0x%08x", d, x);
        pairs_assert_fatal("TWIN_CHECKSUM", d == x, twin_desc(w.tw) + b);
    }
}
// A recorded SIGTERM/SIGINT: stop any be, reset persistence in every context, write meta, exit 128+sig.
static void check_signal() {
    if (!g_sig) return;
    const int sig = (int)g_sig;
    if (g.M.h) g.M.h->stop = 1u;   // release any running be kernel / cuBLAS thread
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    perr::write_line("FAIL SIGNAL " + std::to_string(sig) + " (clean exit at a safe point; persistence reset)");
    if (!perr::exiting().exchange(true)) exit_hook_fn();
    meta("exit_path", jstr("signal"));
    meta("exit_code", jint(128 + sig));
    write_meta();
    fflush(stdout);
    std::_Exit(128 + sig);
}
static void wait_flag(volatile uint32_t* f, double sec, const char* name) {
    double t0 = mono_s();
    while (*f == 0u) {
        check_signal();
        if (mono_s() - t0 > sec) pairs_assert_fatal(name, false, "timeout after " + std::to_string(sec) + " s");
    }
}

// ---- clocks (G7, G8) ----------------------------------------------------------------------------
static double clock_probe(const char* tag) {
    Part& A = g.P.A;
    use(A);
    static u64* d = nullptr;
    if (!d) CK(cudaMalloc(&d, 4 * sizeof(u64)));
    u64 warm = g.tiny ? 20000000ull : 50000000ull, meas = 20000000ull;
    LAUNCH(A, k_spin<<<1, 1, 0, A.s()>>>(warm, nullptr));
    LAUNCH(A, k_spin<<<1, 1, 0, A.s()>>>(meas, d));
    CU(cuStreamSynchronize(A.st));
    u64 h[4]; CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    double cpn = (double)(h[3] - h[1]) / (double)(h[2] - h[0]);
    meta(std::string("clock_") + tag, "{\"gt0\":" + jint((long long)h[0]) + ",\"clk0\":" + jint((long long)h[1]) +
         ",\"gt1\":" + jint((long long)h[2]) + ",\"clk1\":" + jint((long long)h[3]) + ",\"cyc_per_ns\":" + jnum(cpn) + "}");
    return cpn;
}
static void wall_offset(const char* tag) {
    Part& A = g.P.A;
    use(A);
    g.M.h->misc[0] = 0;
    u64 a = now_ns();
    LAUNCH(A, k_stamp<<<1, 1, 0, A.s()>>>(nullptr, 0, dA(&g.M.h->misc[0]), nullptr, nullptr));
    CU(cuStreamSynchronize(A.st));
    u64 b = now_ns();
    u64 gt = g.M.h->misc[0];
    long long off = (long long)gt - (long long)(a + (b - a) / 2);
    meta(std::string("wall_offset_") + tag, "{\"wall_ns\":" + jint((long long)(a + (b - a) / 2)) + ",\"globaltimer_ns\":" +
         jint((long long)gt) + ",\"offset_ns\":" + jint(off) + ",\"roundtrip_ns\":" + jint((long long)(b - a)) + "}");
    pairs_info(std::string("G8_WALL_OFFSET_") + tag, "offset_ns=" + std::to_string(off) + " rtt_ns=" + std::to_string(b - a));
}

// =============================================================================================
// hp workloads (partition A)
// =============================================================================================
struct HpW {
    std::string name;
    bool gemm = false, fma = false;
    char* base = nullptr; size_t arr = 0; uint4 *X = nullptr, *Y = nullptr; size_t n16 = 0;
    GemmW gw;
    uint32_t* smid_d = nullptr;                                   // CTA-0 %smid per launch (copy hp)
    unsigned grid = 0;                                            // copy hp grid: gridA_copy, or --hp-ctas N (MECH T0)
    uint32_t *pg_off_d = nullptr, *pg_lat_d = nullptr, *pg_sink_d = nullptr; uint32_t n_pages = 0;  // page tail
    std::vector<bf16*> Bs; int rot = 1; long li = 0; std::vector<const void*> seq;              // PAIRS2 H1: rotated copies of the GEMM's B
    void* buf() const { return gemm ? (void*)gw.gb.base : (void*)base; }
    size_t bytes() const { return gemm ? gw.gb.bytes : fma ? arr : 2 * arr; }
};
static const size_t kPageBytes = (size_t)2 << 20;   // one probe per 2 MiB page of the hp buffer
static const uint32_t kPageMissCyc = 900;            // page_tail_frac threshold (cycles)
static void setup_hp(HpW& hp, const std::string& name) {
    Part& A = g.P.A;
    hp.name = name;
    double N = 0;
    GemmShape sh;
    if (parse_suffix(name, "copy", N) && (N == 4 || N == 8 || N == 12 || N == 16 || N == 64)) {   // SST: copy4 added (T6 POS); BWMETER: copy64 (2 x 64 MB, HBM probe)
        hp.arr = copy_bytes((int)N);
        hp.n16 = hp.arr / 16;
        use(A);
        CK(cudaMalloc((void**)&hp.base, 2 * hp.arr));
        hp.X = (uint4*)hp.base; hp.Y = (uint4*)(hp.base + hp.arr);
        CK(cudaMemsetAsync(hp.X, 0x5a, hp.arr, A.s()));
        CK(cudaMemsetAsync(hp.Y, 0, hp.arr, A.s()));
        meta("hp", "{\"name\":" + jstr(name) + ",\"kind\":\"copy\",\"bytes_per_array\":" + jint((long long)hp.arr) + "}");
        hp.grid = g.gridA_copy;
        if (has("hp-ctas")) {   // MECH T0 (opt-in): explicit copy hp grid; absent = full gridA_copy (unchanged)
            const long n = std::stol(arg("hp-ctas"));
            if (n < 1 || n > (long)g.gridA_copy) usage("--hp-ctas N: copy hp, 1 <= N <= gridA_copy " + std::to_string(g.gridA_copy));
            hp.grid = (unsigned)n;
            meta("hp_ctas", "{\"grid\":" + jint(n) + ",\"gridA_copy\":" + jint(g.gridA_copy) + "}");
        }
    } else if (name == "fma") {   // SST F3: no memory traffic; base holds the per-thread result store
        hp.fma = true;
        hp.arr = (size_t)g.gridA_copy * 128 * sizeof(float);
        use(A);
        CK(cudaMalloc((void**)&hp.base, hp.arr));
        meta("hp", "{\"name\":\"fma\",\"kind\":\"fma\",\"iters\":" + jint(g_fma_iters) + ",\"grid\":" + jint(g.gridA_copy) +
             ",\"block\":128,\"src\":\"h100_verify_rev17w_r7_2.cu:1632-1638\"}");
    } else if ((name == "gemm512" || name == "prefill_gateup" || name == "down1" || name == "gateup1") && gemm_named(name, sh)) {   // PAIRS4: same table/path
        hp.gemm = true;
        gemm_setup(hp.gw, A, sh);
        meta("hp", "{\"name\":" + jstr(name) + ",\"kind\":\"gemm\",\"M\":" + jint(sh.M) + ",\"N\":" + jint(sh.N) +
             ",\"K\":" + jint(sh.K) + ",\"bytes\":" + jint((long long)hp.gw.gb.bytes) + "}");
    } else usage("unknown --hp " + name);
    use(A);
    CK(cudaMalloc((void**)&hp.smid_d, kMaxBurst * sizeof(uint32_t)));
    hp.n_pages = (uint32_t)std::max<size_t>(1, hp.bytes() / kPageBytes);
    std::vector<uint32_t> off(hp.n_pages);
    for (uint32_t p = 0; p < hp.n_pages; ++p) off[p] = (uint32_t)((size_t)p * (kPageBytes / 4));
    CK(cudaMalloc((void**)&hp.pg_off_d, hp.n_pages * sizeof(uint32_t)));
    CK(cudaMalloc((void**)&hp.pg_lat_d, hp.n_pages * sizeof(uint32_t)));
    CK(cudaMalloc((void**)&hp.pg_sink_d, sizeof(uint32_t)));
    CK(cudaMemcpyAsync(hp.pg_off_d, off.data(), hp.n_pages * sizeof(uint32_t), cudaMemcpyHostToDevice, A.s()));
    CU(cuStreamSynchronize(A.st));
}
static void hp_launch(HpW& hp, int i = -1) {
    Part& A = g.P.A;
    if (hp.gemm) { if (hp.rot > 1) { hp.gw.gb.B = hp.Bs[(size_t)(hp.li++ % hp.rot)]; if (hp.seq.size() < 8) hp.seq.push_back(hp.gw.gb.B); } gemm_run(hp.gw); }
    else if (hp.fma) LAUNCH(A, k_fma_loop<<<g.gridA_copy, 128, 0, A.s()>>>((float*)hp.base, g_fma_iters, i >= 0 ? hp.smid_d + i : nullptr));
    else LAUNCH(A, k_copy<<<hp.grid, 256, 0, A.s()>>>(hp.X, hp.Y, hp.n16, i >= 0 ? hp.smid_d + i : nullptr));
}
// PAIRS2 H1: K copies of B (K*|B| >= 2 x L2), cycled per launch; A and D fixed. K = 1: off.
static void setup_hp_rotate(HpW& hp, int K) {
    g_base.i("hp_rotate_b", K);
    if (K <= 1) { meta("hp_rotate_b", "{\"K\":1}"); return; }
    if (!hp.gemm) usage("--hp-rotate-b needs a GEMM hp");
    const size_t nb = (size_t)hp.gw.sh.K * hp.gw.sh.N * 2;
    use(g.P.A);
    hp.Bs.push_back(hp.gw.gb.B);
    for (int k = 1; k < K; ++k) {
        bf16* b = nullptr; CK(cudaMalloc((void**)&b, nb));
        CK(cudaMemcpy(b, hp.gw.gb.B, nb, cudaMemcpyDeviceToDevice));
        hp.Bs.push_back(b);
    }
    hp.rot = K;
    const double tot = (double)nb * K / MiB;
    pairs_assert("HP_ROTATE_2L2", (double)nb * K >= 2.0 * g.l2_bytes, "total_MiB=" + std::to_string(tot));
    meta("hp_rotate_b", "{\"K\":" + jint(K) + ",\"B_MiB\":" + jnum((double)nb / MiB) + ",\"total_MiB\":" + jnum(tot) + "}");
}
// PAIRS2 H2: run the hp in a loop, sample cpn every ~200 ms; settled at 3 consecutive samples within 0.5%; cap 6 s.
static double warmup_settle(HpW& hp) {
    Part& A = g.P.A;
    use(A);
    static u64* clk = nullptr;
    if (!clk) CK(cudaMalloc(&clk, 4 * sizeof(u64)));
    const double t0 = mono_s(), cap = g.tiny ? 1.0 : 6.0;
    std::vector<double> c;
    bool settled = false;
    while (mono_s() - t0 < cap) {
        const double ts = mono_s();
        while (mono_s() - ts < 0.2) { for (int i = 0; i < 20; ++i) hp_launch(hp); CU(cuStreamSynchronize(A.st)); }
        LAUNCH(A, k_spin<<<1, 1, 0, A.s()>>>(1000000ull, clk));
        CU(cuStreamSynchronize(A.st));
        u64 h[4]; CK(cudaMemcpy(h, clk, sizeof h, cudaMemcpyDeviceToHost));
        c.push_back((double)(h[3] - h[1]) / (double)(h[2] - h[0]));
        if (c.size() >= 3) {
            const auto lo = std::min({c[c.size() - 1], c[c.size() - 2], c[c.size() - 3]});
            const auto hi = std::max({c[c.size() - 1], c[c.size() - 2], c[c.size() - 3]});
            if (hi / lo - 1.0 <= 0.005) { settled = true; break; }
        }
    }
    const double w = mono_s() - t0;
    g_base.d("warmup_s", w);
    meta("warmup", "{\"warmup_s\":" + jnum(w) + ",\"settled\":" + (settled ? "true" : "false") + ",\"samples\":" + jint((long long)c.size()) +
         ",\"final_cpn\":" + jnum(c.empty() ? NAN : c.back()) + ",\"cap_s\":" + jnum(cap) + "}");
    pairs_info("WARMUP", "warmup_s=" + std::to_string(w) + " settled=" + std::to_string((int)settled));
    return w;
}
struct BlockRes {
    double med = 0, mn = 0, mx = 0, cpn = NAN, cpnB = NAN, page_tail = NAN, page_med = NAN;
    u64 t0 = 0, t1 = 0;                    // device stamps: before the first launch, after the last launch
    std::vector<double> t;                 // per-launch cudaEvent ms
    std::vector<uint32_t> smid;            // per-launch CTA-0 %smid (copy hp; empty for GEMM)
};
static void hp_nan_fill(HpW& hp, Part& A) {
    LAUNCH(A, k_fill_nan_bf16<<<256, 256, 0, A.s()>>>((uint16_t*)hp.gw.gb.D, (size_t)hp.gw.sh.M * hp.gw.sh.N));
}
static unsigned long long hp_nonfinite(HpW& hp) {
    Part& A = g.P.A;
    use(A);
    static unsigned long long* c = nullptr;
    if (!c) CK(cudaMalloc(&c, sizeof *c));
    CK(cudaMemsetAsync(c, 0, sizeof *c, A.s()));
    LAUNCH(A, k_count_nonfinite_bf16<<<256, 256, 0, A.s()>>>((const uint16_t*)hp.gw.gb.D, (size_t)hp.gw.sh.M * hp.gw.sh.N, c));
    CU(cuStreamSynchronize(A.st));
    unsigned long long h = 0;
    CK(cudaMemcpy(&h, c, sizeof h, cudaMemcpyDeviceToHost));
    return h;
}
static BlockRes hp_block(HpW& hp, int n, bool refill = false) {
    Part& A = g.P.A;
    use(A);
    static std::vector<cudaEvent_t> ev;
    if ((int)ev.size() < n + 1) {
        ev.resize(n + 1);
        for (auto& e : ev) CK(cudaEventCreate(&e));
    }
    Shared* h = g.M.h;
    h->vic_t0 = 0; h->vic_t1 = 0;
    LAUNCH(A, k_stamp<<<1, 1, 0, A.s()>>>(nullptr, 0, dA(&h->vic_t0), nullptr, nullptr));
    CK(cudaEventRecord(ev[0], A.s()));
    // NaN refill (Veer-approved terms, 2026-11-28): the fill runs AFTER ev[n-1] (end of launch n-2) and BEFORE evS,
    // the last launch's own start event, so it lies outside every timed interval; t[n-1] = evS -> ev[n].
    static cudaEvent_t evS = nullptr;
    if (!evS) CK(cudaEventCreate(&evS));
    const bool rf = refill && hp.gemm;
    for (int i = 0; i < n; ++i) {
        if (rf && i == n - 1) {
            if (plant_is("refill")) { CK(cudaEventRecord(evS, A.s())); hp_nan_fill(hp, A); }   // smoke: fill inside the timed interval
            else { hp_nan_fill(hp, A); CK(cudaEventRecord(evS, A.s())); }
        }
        hp_launch(hp, i);
        CK(cudaEventRecord(ev[i + 1], A.s()));
    }
    // the closing stamp also sets hp_done, which ends the B-partition clock probe (amendment 4c)
    LAUNCH(A, k_stamp<<<1, 1, 0, A.s()>>>(nullptr, 0, dA(&h->vic_t1), dA(&h->hp_done), nullptr));
    // SM clock right after the block, while a co-runner (if any) still runs: 1 ms one-thread k_spin.
    static u64* clk = nullptr;
    if (!clk) CK(cudaMalloc(&clk, 4 * sizeof(u64)));
    LAUNCH(A, k_spin<<<1, 1, 0, A.s()>>>(1000000ull, clk));
    // page-touch tail (translation check, section 15): one ld.global.cg per 2 MiB page of the hp buffer
    LAUNCH(A, k_residency_dep<<<1, 32, 0, A.s()>>>((const uint32_t*)hp.buf(), hp.pg_off_d, hp.n_pages, hp.pg_lat_d, hp.pg_sink_d));
    CU(cuStreamSynchronize(A.st));
    BlockRes r;
    r.t.resize(n);
    for (int i = 0; i < n; ++i) { float ms = 0; CK(cudaEventElapsedTime(&ms, (rf && i == n - 1) ? evS : ev[i], ev[i + 1])); r.t[i] = ms; }
    r.med = median(r.t);
    r.mn = *std::min_element(r.t.begin(), r.t.end());
    r.mx = *std::max_element(r.t.begin(), r.t.end());
    r.t0 = h->vic_t0; r.t1 = h->vic_t1;
    u64 c[4]; CK(cudaMemcpy(c, clk, sizeof c, cudaMemcpyDeviceToHost));
    r.cpn = (double)(c[3] - c[1]) / (double)(c[2] - c[0]);
    if (!hp.gemm) { r.smid.resize(n); CK(cudaMemcpy(r.smid.data(), hp.smid_d, n * sizeof(uint32_t), cudaMemcpyDeviceToHost)); }
    std::vector<uint32_t> pl(hp.n_pages);
    CK(cudaMemcpy(pl.data(), hp.pg_lat_d, hp.n_pages * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    size_t slow = 0; std::vector<double> pd;
    for (uint32_t x : pl) { slow += x > kPageMissCyc; pd.push_back(x); }
    r.page_tail = (double)slow / pl.size();
    r.page_med = median(pd);
    return r;
}

// =============================================================================================
// be co-runners (partition B)
// =============================================================================================
static const long kRingCap = 1L << 16;   // GEMM intervals (device stamps) kept per co phase
enum BeKind { BE_NONE, BE_OCCUPY, BE_STREAM, BE_CHASE, BE_GEMM };
struct BeW {
    std::string name = "none";
    BeKind kind = BE_NONE;
    uint32_t duty = 100;
    // stream / occupy
    size_t sbytes = 0, ntiles = 0; uint32_t throttle = 0; unsigned grid = 0;   // grid: --be-ctas (0 = g.gridB_stream)
    uint4* sbuf = nullptr; uint4* ssink = nullptr; StreamOut* sout = nullptr;
    int su = 0; bool scopy = false; size_t n_wt_u = 0; uint4* sdst = nullptr;   // MECH: k_stream_u<su, scopy> (su 0 = k_stream)
    // chase
    ChaseArr ca{}; u64* ts = nullptr; uint32_t* csink = nullptr;
    // cuBLASLt
    GemmShape sh; GemmW gw;
    double t_gemm_ns = 0; long n_on = 0; u64 off_ns = 0;
    std::thread th; long count = 0;
    u64* ring = nullptr;                                // device (B): [2i] start, [2i+1] end globaltimer of GEMM i
    std::vector<std::pair<u64, u64>> iv;                // this run's GEMM intervals (device stamps), sorted
    long stamps = 0, stamps_tot = 0;                    // k_stamp launches by the cuBLAS thread
    u64 br0 = 0, br1 = 0;                               // opening / closing bracket stamps
    long spins = 0;                                     // off-phase items launched (this run)
    double run_busy = NAN;                              // realised on-fraction (14l): sum GEMM intervals / GEMM run span
    double gemm_ns_tot = 0, span_ns_tot = 0; long spins_tot = 0;   // summed over the process
    double on_ms = 0, off_ms = 0; long cycles = 0;      // device durations of retired GEMM / off-phase items (this run)
    double on_ms_tot = 0, off_ms_tot = 0; long cycles_tot = 0;   // summed over the process
    // onset
    bool onset = false; u64 delay_ns = 0;
    // last run
    u64 t0 = 0, t1 = 0, bytes = 0;
    double stop_lat_ns = NAN;                           // SST F4: stop request -> kernel retired (chase/occupy/stream)
    bool fma = false; float* fsink = nullptr;            // T1: --be fma (kind BE_OCCUPY, k_fma_be)
    unsigned long long mapped_reads = 0;                // T2: host-mapped stop-flag reads in the last run (stream/occupy)
    double gbps() const { return (t1 > t0 && bytes) ? (double)bytes / (double)(t1 - t0) : NAN; }
};

// SST F4
static uint32_t* g_stop_dev = nullptr;
static CUstream g_stop_st = nullptr;
static uint32_t* g_relay = nullptr;   // SST T2: --chase-pollers relay word (device, B)
static bool pre_evict() { return arg("pre-evict", "0") == "1"; }   // SST T3 POS
static Part& beP() { return arg("be-ctx", "b") == "all" ? g.P.ALL : g.P.B; }   // SST T1 POS: GEMM be context
static bool stop_dev_on() { return arg("stop-mem", "host") == "device"; }
static unsigned chase_grid() { return arg("chase-grid") == "b" ? g.P.B.actual : 66u; }

static void read_pair(const std::string& which, size_t& bytes, uint32_t& thr) {
    std::string path = arg("pair");
    if (path.empty()) usage("--be " + which + " needs --pair pair.json");
    std::string t = slurp(path);
    if (t.empty()) usage("cannot read --pair " + path);
    double b = 0, th = 0;
    if (!json_num(t, which + "_bytes", b) || !json_num(t, which + "_throttle_cyc", th)) usage("pair.json lacks " + which + " fields");
    bytes = (size_t)b; thr = (uint32_t)th;
    bool valid = json_true(t, "valid");
    meta("pair", "{\"path\":" + jstr(path) + ",\"valid\":" + (valid ? "true" : "false") + ",\"" + which + "_bytes\":" +
         jint((long long)bytes) + ",\"" + which + "_throttle_cyc\":" + jint(thr) + "}");
    pairs_info("PAIR_JSON", path + " valid=" + (valid ? "true" : "false"));
}

static void be_alloc_stream(BeW& b) {
    Part& B = g.P.B;
    use(B);
    b.kind = BE_STREAM;
    b.ntiles = b.sbytes / kTileBytes;
    if (b.ntiles == 0) usage("stream footprint below one 16 KiB tile");
    CK(cudaMalloc((void**)&b.sbuf, b.sbytes));
    CK(cudaMemsetAsync(b.sbuf, 0x11, b.sbytes, B.s()));
    CK(cudaMalloc((void**)&b.ssink, (size_t)g.gridB_stream * kStreamThreads * sizeof(uint4)));
    CK(cudaMalloc((void**)&b.sout, sizeof(StreamOut)));
}
static double gemm_time_ms(GemmW& w, int n);

static void be_start(BeW& b);
static void be_wait_started(BeW& b);
static void be_stop(BeW& b);
static void setup_be(BeW& b, const std::string& name, uint32_t duty) {
    Part& B = g.P.B;
    b.name = name; b.duty = duty;
    double S = 0;
    if (name == "none") b.kind = BE_NONE;
    else if (name == "occupy" || name == "fma") {
        use(B); b.kind = BE_OCCUPY; b.fma = name == "fma";
        CK(cudaMalloc((void**)&b.sout, sizeof(StreamOut)));
        if (b.fma) CK(cudaMalloc((void**)&b.fsink, (size_t)g.gridB_occupy * kStreamThreads * sizeof(float)));
    } else if (parse_suffix(name, "stream", S)) {
        b.sbytes = stream_bytes(S);
        be_alloc_stream(b);
    } else if (name == "copy64") {   // MECH: copy be (identical-pair control), k_stream_u<1, true> over 2 x 64 MB
        b.sbytes = copy_bytes(64);
        be_alloc_stream(b);
        CK(cudaMalloc((void**)&b.sdst, b.sbytes));
        CK(cudaMemsetAsync(b.sdst, 0, b.sbytes, B.s()));
        b.scopy = true; b.su = 1; b.n_wt_u = b.sbytes / (32 * 16);
    } else if ((name == "small" || name == "large") && has("twin-sizes")) {   // SST F5: in-process twins, no throttle
        const std::string ts = arg("twin-sizes");
        const size_t c = ts.find(',');
        if (c == std::string::npos) usage("--twin-sizes S_small,S_large");
        const double Ss = std::stod(ts.substr(0, c)), Sl = std::stod(ts.substr(c + 1));
        BeW tw[2];
        for (int k = 0; k < 2; ++k) { tw[k].name = k ? "large" : "small"; tw[k].sbytes = stream_bytes(k ? Sl : Ss); be_alloc_stream(tw[k]); }
        std::string sm = "{\"S_small\":" + jnum(Ss) + ",\"S_large\":" + jnum(Sl) + ",\"throttle_cyc\":0";
        double mean[2] = {0, 0};
        for (int k = 0; k < 2; ++k) {
            sm += std::string(",\"") + tw[k].name + "_gbps\":[";
            for (int r = 0; r < 5; ++r) {
                be_start(tw[k]); be_wait_started(tw[k]);
                std::this_thread::sleep_for(std::chrono::microseconds((long)(meas_ms() * 1000)));
                be_stop(tw[k]);
                sm += (r ? "," : "") + jnum(tw[k].gbps()); mean[k] += tw[k].gbps() / 5;
            }
            sm += "]";
        }
        const double ratio = mean[1] / mean[0];
        meta("twin_solo", sm + ",\"rate_ratio_large_over_small\":" + jnum(ratio) + "}");
        pairs_info("TWIN_SOLO", "ratio=" + std::to_string(ratio));
        const int k = name == "large";
        b.sbytes = tw[k].sbytes; b.throttle = 0; b.kind = BE_STREAM; b.ntiles = tw[k].ntiles;
        b.sbuf = tw[k].sbuf; b.ssink = tw[k].ssink; b.sout = tw[k].sout;
        use(B);
        CK(cudaFree(tw[1 - k].sbuf)); CK(cudaFree(tw[1 - k].ssink)); CK(cudaFree(tw[1 - k].sout));
    } else if (name == "small" || name == "large") {
        read_pair(name, b.sbytes, b.throttle);
        be_alloc_stream(b);
    } else if (parse_suffix(name, "chase", S)) {
        use(B); b.kind = BE_CHASE;
        size_t n = stream_bytes(S) / 4;
        b.ca = chase_fill_private(n, false, g_stressor_rng, 0xC0FFEEu);
        CK(cudaStreamSynchronize(0));   // chase_fill uploads on the legacy stream: finish before partition-stream use
        CK(cudaMalloc((void**)&b.ts, 2 * sizeof(u64)));
        CK(cudaMalloc((void**)&b.csink, std::max(66u, chase_grid()) * 128 * sizeof(uint32_t)));
    } else if (is_twin(name) || ((is_be_gemm(name) || (name == "gemm8192" && g.mode == "pilot")) && gemm_named(name, b.sh))) {   // T1: gemm8192 be (pilot only)
        b.kind = BE_GEMM;
        b.gw.lt_be = g_lt_algo >= 0 && !is_twin(name);   // --lt-algo: BE only; the hp keeps its --blas path and plan
        if (is_twin(name)) { gemm_named("gateup1", b.sh); b.gw.tw = twin_args(name); }   // MECH: D1's shape and allocation
        gemm_setup(b.gw, beP(), b.sh);
        use(beP());
        CK(cudaMalloc((void**)&b.ring, 2 * kRingCap * sizeof(u64)));
        b.t_gemm_ns = gemm_time_ms(b.gw, 10) * 1e6;
        if (duty < 100) {
            double on_ns = (double)kDutyPeriodNs * duty / 100.0;
            b.n_on = std::max(1L, std::lround(on_ns / b.t_gemm_ns));
            b.off_ns = (u64)((double)b.n_on * b.t_gemm_ns * (100.0 - duty) / duty);
        }
    } else usage("unknown --be " + name);
    if (duty != 100 && b.kind != BE_STREAM && b.kind != BE_GEMM) usage("--duty applies only to stream/small/large/cuBLASLt be");
    std::string m = "{\"name\":" + jstr(name) + ",\"duty_pct\":" + jint(duty);
    if (has("stream-unroll")) {   // MECH H1: in-flight loads per thread, k_stream_u<u> for every u (no flag = k_stream, unchanged)
        const int u = std::stoi(arg("stream-unroll"));
        if (b.kind != BE_STREAM || b.scopy || !(u == 1 || u == 2 || u == 4 || u == 8) || duty != 100 || b.throttle || g.mode == "onset" ||
            b.sbytes % ((size_t)u * 32 * 16))
            usage("--stream-unroll 1|2|4|8: streamS be, --duty 100, no throttle, not onset");
        b.su = u; b.n_wt_u = b.sbytes / ((size_t)u * 32 * 16);
    }
    if (b.scopy && (duty != 100 || g.mode == "onset")) usage("--be copy64: --duty 100, not onset");
    if (has("be-ctas") && arg("be-ctas") == "hp") {   // MECH T0: be grid = the hp copy grid (CTA counts equalised)
        b.grid = g.gridA_copy;
        if (b.kind != BE_STREAM || b.grid < 1 || b.grid > g.gridB_stream) usage("--be-ctas hp: stream/copy be, gridA_copy <= " + std::to_string(g.gridB_stream));
        m += ",\"be_ctas\":" + jint(b.grid) + ",\"be_ctas_from\":\"hp\"";
    } else if (has("be-ctas")) {   // PAIRS2: rate by the number of active CTAs (grid-stride kernel), not spin delays
        b.grid = (unsigned)std::stoul(arg("be-ctas"));
        if (b.kind != BE_STREAM || b.grid < 1 || b.grid > g.gridB_stream) usage("--be-ctas N: stream be, 1 <= N <= " + std::to_string(g.gridB_stream));
        m += ",\"be_ctas\":" + jint(b.grid);
    }
    if (b.kind == BE_STREAM) m += ",\"bytes\":" + jint((long long)b.sbytes) + ",\"throttle_cyc\":" + jint(b.throttle) +
                                 ",\"grid\":" + jint(g.gridB_stream) + ",\"period_ns\":" + jint(kDutyPeriodNs);
    if (b.kind == BE_STREAM && (b.su || b.scopy || has("stream-unroll")))   // MECH: be_gbps counts read + written bytes
        m += ",\"stream_mode\":" + jstr(b.scopy ? "copy" : "ro") + ",\"stream_unroll\":" + jint(b.su) +
             ",\"kernel\":" + jstr(b.su ? "k_stream_u" : "k_stream") + ",\"read_bytes_per_elem\":16,\"write_bytes_per_elem\":" +
             jint(b.scopy ? 16 : 0) + ",\"n_wt\":" + jint((long long)(b.su ? b.n_wt_u : b.ntiles * kWarpTilesPerTile));
    if (b.kind == BE_OCCUPY) m += ",\"grid\":" + jint(g.gridB_occupy);
    if (b.kind == BE_CHASE) m += ",\"bytes\":" + jint((long long)(b.ca.n * 4)) + ",\"grid\":\"" + std::to_string(chase_grid()) +
                                 "x128\",\"atomics\":" + jstr(arg("chase-atomics", "hot")) + ",\"pollers\":" + jstr(arg("chase-pollers", "all")) + ",\"backoff_ns\":" + jstr(arg("chase-backoff-ns", "0"));
    if (b.kind != BE_GEMM) m += ",\"stop_mem\":" + jstr(arg("stop-mem", "host"));
    if (b.kind == BE_GEMM) m += ",\"M\":" + jint(b.sh.M) + ",\"N\":" + jint(b.sh.N) + ",\"K\":" + jint(b.sh.K) +
                               ",\"t_gemm_solo_ns\":" + jnum(b.t_gemm_ns) + ",\"duty_n_on\":" + jint(b.n_on) +
                               ",\"duty_off_ns\":" + jint((long long)b.off_ns) +
                               ",\"duty_period_ns\":" + jnum(b.n_on ? b.n_on * b.t_gemm_ns + (double)b.off_ns : 0.0);
    meta("be", m + "}");
}

// cuBLAS be: host thread, <= 4 items in flight. Every GEMM is bracketed on the be stream by two device
// globaltimer stamps written into a device ring (amendment 4, 14j); the "started" flag is set by the stamp
// after the first GEMM. Opening/closing stamps bracket the whole run (logged, not used for overlap). An
// 8-slot ring of timing events (item i waits for item i-4; item i-5's event is intact) gives each retired
// item's device duration, from which the realised duty on-fraction and period are computed (14l).
static void gemm_thread(BeW* b) {
    Part& B = beP();
    CU(cuCtxSetCurrent(B.ctx));
    Shared* h = g.M.h;
    if (b->onset) {
        while (h->walk_t0 == 0ull && h->stop == 0u) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::nanoseconds(b->delay_ns));
    }
    LAUNCH(B, k_stamp<<<1, 1, 0, B.s()>>>(nullptr, 0, g.M.dev(B, &h->agg_t0), nullptr, nullptr)); ++b->stamps;
    cudaEvent_t ev[8];
    bool isg[8] = {false, false, false, false, false, false, false, false};
    for (auto& e : ev) CK(cudaEventCreate(&e));
    long item = 0, gemms = 0;
    // Planted fault (run_gated.pbs D1 preflight self-check only, 29 Nov): PAIRS_D1_STALL_US > 0 sleeps on the host before each
    // GEMM issue, so the 4-deep queue drains and the GPU idles waiting for launches (the gpu01 E1 symptom). Unset = no change.
    const char* stall_env = getenv("PAIRS_D1_STALL_US");
    const long stall_us = stall_env ? atol(stall_env) : 0;
    auto retire = [&](long j) {
        if (j >= 1) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, ev[(j - 1) & 7], ev[j & 7]));
            if (isg[j & 7]) b->on_ms += ms; else { b->off_ms += ms; ++b->cycles; }
        }
    };
    while (h->stop == 0u) {
        if (item >= 4) { CK(cudaEventSynchronize(ev[(item - 4) & 7])); retire(item - 4); }
        const bool spin = b->duty < 100 && (item % (b->n_on + 1)) == b->n_on;
        if (spin) { LAUNCH(B, k_spin<<<1, 1, 0, B.s()>>>(b->off_ns, nullptr)); ++b->spins; }
        else {
            if (stall_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(stall_us));
            u64* slot = b->ring + 2 * (gemms % kRingCap);
            LAUNCH(B, k_stamp<<<1, 1, 0, B.s()>>>(nullptr, 0, slot, nullptr, nullptr)); ++b->stamps;
            gemm_run(b->gw);
            LAUNCH(B, k_stamp<<<1, 1, 0, B.s()>>>(nullptr, 0, slot + 1, gemms == 0 ? g.M.dev(B, &h->agg_started) : nullptr, nullptr));
            ++b->stamps;
            ++gemms;
        }
        isg[item & 7] = !spin;
        CK(cudaEventRecord(ev[item & 7], B.s()));
        ++item;
    }
    LAUNCH(B, k_stamp<<<1, 1, 0, B.s()>>>(nullptr, 0, g.M.dev(B, &h->agg_t1), nullptr, nullptr)); ++b->stamps;
    CU(cuStreamSynchronize(B.st));
    for (long j = std::max(0L, item - 4); j < item; ++j) retire(j);
    for (auto& e : ev) CK(cudaEventDestroy(e));
    b->count = gemms;
}

static StopScopeKind ssk(int k) {
    return k == BE_STREAM ? SSK_STREAM : k == BE_OCCUPY ? SSK_OCCUPY : k == BE_CHASE ? SSK_CHASE : k == BE_GEMM ? SSK_GEMM : SSK_NONE;
}
static void be_start(BeW& b) {
    Shared* h = g.M.h;
    h->stop = 0; h->agg_started = 0; h->agg_t0 = 0; h->agg_t1 = 0;
    b.t0 = b.t1 = b.bytes = 0; b.count = 0;
    b.iv.clear(); b.stamps = 0; b.br0 = b.br1 = 0; b.spins = 0; b.run_busy = NAN;
    b.on_ms = b.off_ms = 0; b.cycles = 0;
    if (b.kind == BE_NONE) return;
    Part& B = g.P.B;
    use(B);
    uint32_t* stopB = dB(&h->stop);
    if (stop_dev_on() && stop_dev_applies(ssk(b.kind))) {   // SST F4 + T2: device stop flag for EVERY device-polling be
        use(B);
        if (!g_stop_dev) { CK(cudaMalloc((void**)&g_stop_dev, sizeof(uint32_t))); CU(cuStreamCreate(&g_stop_st, CU_STREAM_NON_BLOCKING)); }
        CK(cudaMemsetAsync(g_stop_dev, 0, sizeof(uint32_t), B.s()));
        if (!plant_is("mapped_reads")) stopB = g_stop_dev;   // smoke: kernels keep reading the mapped flag
    }
    {   // T2: count reads of the host-mapped stop flag during this run (kernels_new.cuh stop_rd)
        const unsigned long long ma = (unsigned long long)(const void*)dB(&h->stop);
        const unsigned long long z = 0;
        CK(cudaMemcpyToSymbol(g_mapped_stop_addr, &ma, sizeof ma));
        CK(cudaMemcpyToSymbol(g_mapped_stop_reads, &z, sizeof z));
        if (stop_dev_on() && b.kind == BE_CHASE)   // chase kernels are verbatim r7.2 (no stop_rd): pointer assert instead
            pairs_assert_fatal("STOP_DEV_CHASE_PTR", stopB != dB(&h->stop), "chase stop pointer must be the device flag");
    }
    uint32_t* startedB = dB(&h->agg_started);
    u64* t0B = dB(&h->agg_t0);
    u64* walkB = dB(&h->walk_t0);
    cudaStream_t s2 = (cudaStream_t)g.B2;
    StreamOut init{0ull, ~0ull, 0ull, 0u, 0u};
    switch (b.kind) {
    case BE_STREAM:
        CK(cudaMemcpyAsync(b.sout, &init, sizeof init, cudaMemcpyHostToDevice, B.s()));
        if (b.onset) {   // device wait: k_stamp (resident first) waits for the sampler's start + delay, releases k_stream
            LAUNCH(B, k_stamp<<<1, 1, 0, s2>>>(walkB, b.delay_ns, nullptr, startedB, stopB));
            LAUNCH(B, k_stream<<<b.grid ? b.grid : g.gridB_stream, kStreamThreads, 0, B.s()>>>(b.sbuf, b.ntiles, b.throttle, b.duty,
                   kDutyPeriodNs, stopB, startedB, b.sout, nullptr, nullptr, b.ssink));
        } else if (b.su) {   // MECH (opt-in): unroll / copy variants
            const unsigned gr = b.grid ? b.grid : g.gridB_stream;
            if (b.scopy) LAUNCH(B, k_stream_u<1, true><<<gr, kStreamThreads, 0, B.s()>>>(b.sbuf, b.sdst, b.n_wt_u, stopB, b.sout, t0B, startedB, b.ssink));
            else if (b.su == 1) LAUNCH(B, k_stream_u<1, false><<<gr, kStreamThreads, 0, B.s()>>>(b.sbuf, nullptr, b.n_wt_u, stopB, b.sout, t0B, startedB, b.ssink));
            else if (b.su == 4) LAUNCH(B, k_stream_u<4, false><<<gr, kStreamThreads, 0, B.s()>>>(b.sbuf, nullptr, b.n_wt_u, stopB, b.sout, t0B, startedB, b.ssink));
            else if (b.su == 2) LAUNCH(B, k_stream_u<2, false><<<gr, kStreamThreads, 0, B.s()>>>(b.sbuf, nullptr, b.n_wt_u, stopB, b.sout, t0B, startedB, b.ssink));
            else LAUNCH(B, k_stream_u<8, false><<<gr, kStreamThreads, 0, B.s()>>>(b.sbuf, nullptr, b.n_wt_u, stopB, b.sout, t0B, startedB, b.ssink));
        } else {
            LAUNCH(B, k_stream<<<b.grid ? b.grid : g.gridB_stream, kStreamThreads, 0, B.s()>>>(b.sbuf, b.ntiles, b.throttle, b.duty,
                   kDutyPeriodNs, stopB, nullptr, b.sout, t0B, startedB, b.ssink));
        }
        break;
    case BE_OCCUPY:
        CK(cudaMemcpyAsync(b.sout, &init, sizeof init, cudaMemcpyHostToDevice, B.s()));
        if (b.fma) LAUNCH(B, k_fma_be<<<g.gridB_occupy, kStreamThreads, 0, B.s()>>>(stopB, b.sout, t0B, startedB, b.fsink));
        else LAUNCH(B, k_occupy<<<g.gridB_occupy, kStreamThreads, 0, B.s()>>>(stopB, b.sout, t0B, startedB));
        break;
    case BE_CHASE: {
        u64 ti[2] = {~0ull, 0ull};
        CK(cudaMemcpyAsync(b.ts, ti, sizeof ti, cudaMemcpyHostToDevice, B.s()));
        // k_stressor's go gate is agg_started; the release k_stamp (second B stream) sets it,
        // after the sampler's start + delay in onset mode.
        if (arg("chase-atomics", "hot") == "off")
        {
            if (!g_relay) { CK(cudaMalloc((void**)&g_relay, sizeof(uint32_t))); }
            CK(cudaMemsetAsync(g_relay, 0, sizeof(uint32_t), B.s()));
            LAUNCH(B, k_stressor_na<<<chase_grid(), 128, 0, B.s()>>>(b.ca.d, (uint32_t)b.ca.n, 0xFFFFFFFFu, stopB, b.ts, b.csink, startedB,
                   (uint32_t)std::stoul(arg("chase-pollers", "0")), g_relay, (uint32_t)std::stoul(arg("chase-backoff-ns", "0"))));
        }
        else
            LAUNCH(B, k_stressor<<<chase_grid(), 128, 0, B.s()>>>(b.ca.d, (uint32_t)b.ca.n, 0xFFFFFFFFu, stopB, b.ts, b.csink, startedB));
        LAUNCH(B, k_stamp<<<1, 1, 0, s2>>>(b.onset ? walkB : nullptr, b.delay_ns, t0B, startedB, stopB));
        break;
    }
    case BE_GEMM:
        b.th = std::thread(gemm_thread, &b);
        break;
    default: break;
    }
}
static void be_wait_started(BeW& b) {
    if (b.kind == BE_NONE) return;
    wait_flag(&g.M.h->agg_started, 10.0, "BE_STARTED");
}
static void be_stop(BeW& b) {
    if (b.kind == BE_NONE) return;
    Shared* h = g.M.h;
    const u64 stop_t0 = now_ns();
    h->stop = 1u;
    const bool sdev = stop_dev_on() && stop_dev_applies(ssk(b.kind));
    if (sdev) { use(g.P.B); CU(cuMemsetD32Async((CUdeviceptr)g_stop_dev, 1u, 1, g_stop_st)); }
    if (b.kind == BE_GEMM) {
        b.th.join();
        b.br0 = h->agg_t0; b.br1 = h->agg_t1;
        b.on_ms_tot += b.on_ms; b.off_ms_tot += b.off_ms; b.cycles_tot += b.cycles; b.stamps_tot += b.stamps;
        const long nk = std::min(b.count, kRingCap);
        std::vector<u64> rv(2 * nk);
        if (nk) { use(beP()); CK(cudaMemcpy(rv.data(), b.ring, rv.size() * sizeof(u64), cudaMemcpyDeviceToHost)); }
        for (long i = 0; i < nk; ++i) b.iv.push_back({rv[2 * i], rv[2 * i + 1]});
        std::sort(b.iv.begin(), b.iv.end());
        if (b.count > kRingCap) pairs_info("GEMM_RING_WRAP", std::to_string(b.count) + " GEMMs, last " + std::to_string(kRingCap) + " kept");
        // G4 (14j): the be span is the GEMM intervals, not the bracketing stamps
        b.t0 = b.iv.empty() ? 0ull : b.iv.front().first;
        b.t1 = b.iv.empty() ? 0ull : b.iv.back().second;
        double sdur = 0;
        for (const auto& x : b.iv) sdur += (double)(x.second - x.first);
        b.run_busy = b.t1 > b.t0 ? sdur / (double)(b.t1 - b.t0) : NAN;
        b.gemm_ns_tot += sdur; b.span_ns_tot += (double)(b.t1 - b.t0); b.spins_tot += b.spins;
        b.bytes = (u64)b.count * (u64)b.gw.gb.bytes;   // nominal: operand bytes per GEMM x GEMMs
        return;
    }
    Part& B = g.P.B;
    use(B);
    CU(cuStreamSynchronize(B.st));
    b.stop_lat_ns = (double)(now_ns() - stop_t0);   // SST T2 liveness: stop request -> be kernel retired
    CU(cuStreamSynchronize(g.B2));
    if (b.kind == BE_CHASE) {
        u64 ti[2]; CK(cudaMemcpy(ti, b.ts, sizeof ti, cudaMemcpyDeviceToHost));
        b.t0 = ti[0]; b.t1 = ti[1]; b.bytes = 0;
    } else {
        StreamOut o; CK(cudaMemcpy(&o, b.sout, sizeof o, cudaMemcpyDeviceToHost));
        b.t0 = o.t0; b.t1 = o.t1; b.bytes = o.bytes;
    }
    CK(cudaMemcpyFromSymbol(&b.mapped_reads, g_mapped_stop_reads, sizeof b.mapped_reads));
    if (b.kind == BE_STREAM || b.kind == BE_OCCUPY) {   // T2: device run 0 reads; host run > 0 (counter alive)
        char d[160];
        snprintf(d, sizeof d, "stop_mem=%s mapped_stop_reads=%llu", stop_dev_on() ? "device" : "host", b.mapped_reads);
        pairs_assert("STOP_MAPPED_READS", mapped_reads_ok(stop_dev_on(), b.mapped_reads), d);
    }
}
static void be_row(Row& r, const BeW& b) {
    if (b.kind == BE_NONE) return;
    r.d("be_gbps", b.gbps()).u("t_be_start_ns", b.t0).u("t_be_stop_ns", b.t1).d("stop_lat_ns", b.stop_lat_ns);
    if (b.kind == BE_GEMM) r.i("be_count", b.count);
    if (b.kind == BE_STREAM) r.i("throttle_cyc", b.throttle);
    if (b.kind == BE_STREAM || b.kind == BE_OCCUPY) r.u("mapped_stop_reads", b.mapped_reads);
}

// cudaEvent median of n launches of plan pl in part p (3 warm-up launches first).
static double gemm_time_ms(GemmW& w, int n) {
    check_signal();
    Part& p = *w.part;
    use(p);
    for (int i = 0; i < 3; ++i) gemm_run(w);
    std::vector<cudaEvent_t> ev(n + 1);
    for (auto& e : ev) CK(cudaEventCreate(&e));
    CK(cudaEventRecord(ev[0], p.s()));
    for (int i = 0; i < n; ++i) { gemm_run(w); CK(cudaEventRecord(ev[i + 1], p.s())); }
    CU(cuStreamSynchronize(p.st));
    std::vector<double> t(n);
    for (int i = 0; i < n; ++i) { float ms = 0; CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); t[i] = ms; }
    for (auto& e : ev) CK(cudaEventDestroy(e));
    return median(t);
}

// =============================================================================================
// persistence (--persist off|real|placebo, --P MiB)
// =============================================================================================
static void setup_persist(const std::string& mode, double P_MiB, void* base, size_t bytes) {
    Part& A = g.P.A;
    size_t limit = 0;
    float hit = 0;
    if (mode != "off") {
        limit = std::min((size_t)(P_MiB * (double)MiB), g.persist_max);
        persist_set(A, limit);
    }
    size_t rbA = persist_readback(A), rbB = persist_readback(g.P.B);
    std::string wb = "none";
    if ((mode == "real" || mode == "placebo") && P_MiB <= 0.0) {
        wb = "none_P0";   // amendment 3f: P = 0 sets no window (identical to off)
        pairs_info("PERSIST_WINDOW", "P=0: no window set (amendment 3f)");
    } else if (mode == "real" || mode == "placebo") {
        void* w = base;
        if (mode == "placebo") {
            use(A);
            CK(cudaMalloc(&w, bytes));   // placebo: allocated only, never written or read
        }
        if (g.window_max > 0) { hit = set_window(A, w, bytes, limit, g.window_max); wb = mode == "real" ? "own_buffer" : "untouched_buffer"; }
        else pairs_info("PERSIST_WINDOW", "accessPolicyMaxWindowSize=0: no window set");
    }
    g_base.s("persist", mode).d("P_set_MiB", (double)limit / MiB).d("P_readback_A_MiB", (double)rbA / MiB)
          .d("P_readback_B_MiB", (double)rbB / MiB).d("hit_ratio", hit);
    meta("persist", "{\"mode\":" + jstr(mode) + ",\"P_req_MiB\":" + jnum(P_MiB) + ",\"limit_bytes\":" + jint((long long)limit) +
         ",\"readback_A_bytes\":" + jint((long long)rbA) + ",\"readback_B_bytes\":" + jint((long long)rbB) +
         ",\"window\":" + jstr(wb) + ",\"window_bytes\":" + jint((long long)std::min(bytes, g.window_max)) +
         ",\"hit_ratio\":" + jnum(hit) + "}");
    pairs_info("PERSIST", "mode=" + mode + " limit=" + std::to_string(limit) + " readback_A=" + std::to_string(rbA) +
               " readback_B=" + std::to_string(rbB) + " hitRatio=" + std::to_string(hit));
}

// PAIRS2 P1: persisting window over the hp GEMM's A matrix, or an untouched equal-size placebo buffer.
static void setup_persist_buf(const std::string& mode, double mib, HpW& hp) {
    g_base.s("persist_buf", mode);
    if (mode == "none") { meta("persist_buf", "{\"mode\":\"none\"}"); return; }
    if (!hp.gemm) usage("--persist-buf needs a GEMM hp");
    Part& A = g.P.A;
    const size_t nb = (size_t)hp.gw.sh.M * hp.gw.sh.K * 2;
    const size_t limit = std::min((size_t)(mib * (double)MiB), g.persist_max);
    persist_set(A, limit);
    const size_t rb = persist_readback(A);
    void* w = hp.gw.gb.A;
    if (mode == "placebo") { use(A); CK(cudaMalloc(&w, nb)); }   // allocated only, never written or read
    float hit = 0;
    if (g.window_max > 0) hit = set_window(A, w, nb, limit, g.window_max);
    cudaStreamAttrValue a{};
    use(A);
    CK(cudaStreamGetAttribute(A.s(), cudaStreamAttributeAccessPolicyWindow, &a));
    // set-aside: granted >= requested passes (the driver rounds up; granularity = granted/requested is logged)
    const bool rb_ok = rb >= limit;
    pairs_assert("PERSIST_BUF_READBACK", rb_ok, "requested=" + std::to_string(limit) + " granted=" + std::to_string(rb) +
                 " granularity=" + std::to_string(limit ? (double)rb / limit : 0.0));
    // window: FAIL only if the stream's window differs from what was set
    const auto& W = a.accessPolicyWindow;
    const bool win_ok = W.base_ptr == w && W.num_bytes == std::min(nb, g.window_max) && W.hitRatio == hit &&
                        W.hitProp == cudaAccessPropertyPersisting;
    pairs_assert("PERSIST_BUF_WINDOW", win_ok, "base_match=" + std::to_string(W.base_ptr == w) + " num_bytes=" +
                 std::to_string(W.num_bytes) + " hitRatio=" + std::to_string(W.hitRatio) + " hitProp=" + std::to_string((int)W.hitProp));
    const bool ok = rb_ok && win_ok;
    g_base.s("persist", mode == "A" ? "real" : "placebo").d("P_set_MiB", (double)limit / MiB)
          .d("P_readback_A_MiB", (double)rb / MiB).d("hit_ratio", hit);
    meta("persist_buf", "{\"mode\":" + jstr(mode) + ",\"req_MiB\":" + jnum(mib) + ",\"limit_bytes\":" + jint((long long)limit) +
         ",\"readback_bytes\":" + jint((long long)rb) + ",\"granularity\":" + jnum(limit ? (double)rb / limit : NAN) + ",\"window_bytes\":" + jint((long long)a.accessPolicyWindow.num_bytes) +
         ",\"hit_ratio\":" + jnum(a.accessPolicyWindow.hitRatio) + ",\"readback_ok\":" + (ok ? "true" : "false") + "}");
}
// PAIRS2 P2: low-power occupier. Resident CTAs hold A's warp slots; thread 0 sleeps ~1 ms then reads a device flag
// (<= 1 kHz per CTA); the other threads wait at the barrier. No other memory traffic.
__global__ void k_hold(const volatile uint32_t* stop, uint32_t* started) {
    __shared__ uint32_t s_stop;
    if (threadIdx.x == 0) { atomicAdd(started, 1u); s_stop = 0u; }
    __syncthreads();
    for (;;) {
        if (threadIdx.x == 0) {   // device-scope load (LDG.STRONG.GPU), not .SYS
            __nanosleep(1000000u);
            uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"((const uint32_t*)stop) : "memory");
            s_stop = v;
        }
        __syncthreads();
        if (s_stop) break;
        __syncthreads();
    }
}
struct Hold { uint32_t *stop = nullptr, *started = nullptr; cudaStream_t side = nullptr; unsigned grid = 0; };
static Hold g_hold;
static void hold_init() {
    Part& A = g.P.A;
    use(A);
    CK(cudaMalloc((void**)&g_hold.stop, 2 * sizeof(uint32_t)));
    g_hold.started = g_hold.stop + 1;
    CK(cudaStreamCreateWithFlags(&g_hold.side, cudaStreamNonBlocking));
    int per = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_hold, 1024, 0));
    g_hold.grid = A.actual * (unsigned)std::max(per, 1);
    meta("hold", "{\"grid\":" + jint(g_hold.grid) + ",\"block\":1024,\"per_sm\":" + jint(per) + ",\"sms\":" + jint(A.actual) +
         ",\"poll\":\"thread 0, __nanosleep(1 ms) then device flag\"}");
}
static void hold_start() {
    Part& A = g.P.A;
    use(A);
    const uint32_t z[2] = {0u, 0u};
    CK(cudaMemcpyAsync(g_hold.stop, z, sizeof z, cudaMemcpyHostToDevice, g_hold.side));
    CK(cudaStreamSynchronize(g_hold.side));
    LAUNCH(A, k_hold<<<g_hold.grid, 1024, 0, A.s()>>>(g_hold.stop, g_hold.started));
    const double t0 = mono_s();
    uint32_t n = 0;
    while (n < g_hold.grid) {
        CK(cudaMemcpyAsync(&n, g_hold.started, sizeof n, cudaMemcpyDeviceToHost, g_hold.side));
        CK(cudaStreamSynchronize(g_hold.side));
        if (mono_s() - t0 > 2.0) pairs_assert_fatal("HOLD_RESIDENT", false, std::to_string(n) + " of " + std::to_string(g_hold.grid));
    }
}
static void hold_stop() {
    use(g.P.A);
    const uint32_t one = 1u;
    CK(cudaMemcpyAsync(g_hold.stop, &one, sizeof one, cudaMemcpyHostToDevice, g_hold.side));
    CK(cudaStreamSynchronize(g_hold.side));
    CU(cuStreamSynchronize(g.P.A.st));
}

// =============================================================================================
// sampler (partition A)
// =============================================================================================
struct Sampler {
    ChaseArr ca{};
    uint32_t hops = 0;
    uint32_t *lat_d = nullptr, *sink_d = nullptr, *smid_d = nullptr, *off_d = nullptr, *rlat_d = nullptr;
    u64* gtl_d = nullptr;
    std::vector<uint32_t> line_of_hop;     // byte offset (128-B line aligned) loaded by hop h
};
static Sampler g_s;
struct SRes { std::vector<uint32_t> lat, rlat; u64 g0 = 0, g1 = 0; uint32_t smid = 0; };

static void sampler_init() {
    Part& A = g.P.A;
    use(A);
    size_t n = sampler_bytes() / 4;
    g_s.ca = chase_fill_private(n, true, g_victim_rng, 0x5A3Du);
        CK(cudaStreamSynchronize(0));   // chase_fill uploads on the legacy stream: finish before partition-stream use
    g_s.hops = sampler_hops();
    std::vector<char> touched(n / 32, 0);
    g_s.line_of_hop.resize(g_s.hops);
    uint32_t idx = 0;
    for (uint32_t h = 0; h < g_s.hops; ++h) {      // the walk k_concurrent_hops makes (idx 0 first)
        g_s.line_of_hop[h] = (idx * 4u) & ~127u;
        touched[idx / 32] = 1;
        idx = g_s.ca.h_chain[idx % n];
    }
    std::vector<uint32_t> free_lines;
    for (size_t l = 0; l < touched.size(); ++l) if (!touched[l]) free_lines.push_back((uint32_t)l);
    pairs_assert_fatal("SAMPLER_UNTOUCHED_LINES", free_lines.size() >= kResLines,
                       std::to_string(free_lines.size()) + " untouched lines");
    std::mt19937 rng(4242u);
    std::shuffle(free_lines.begin(), free_lines.end(), rng);
    std::vector<uint32_t> off(kResLines);
    for (uint32_t i = 0; i < kResLines; ++i) off[i] = free_lines[i] * 32u;
    g_s.ca.h_chain.clear(); g_s.ca.h_chain.shrink_to_fit();
    CK(cudaMalloc((void**)&g_s.lat_d, g_s.hops * sizeof(uint32_t)));
    CK(cudaMalloc((void**)&g_s.sink_d, 4 * sizeof(uint32_t)));
    CK(cudaMalloc((void**)&g_s.smid_d, sizeof(uint32_t)));
    CK(cudaMalloc((void**)&g_s.gtl_d, sizeof(u64)));
    CK(cudaMalloc((void**)&g_s.rlat_d, kResLines * sizeof(uint32_t)));
    CK(cudaMalloc((void**)&g_s.off_d, kResLines * sizeof(uint32_t)));
    CK(cudaMemcpyAsync(g_s.off_d, off.data(), kResLines * sizeof(uint32_t), cudaMemcpyHostToDevice, A.s()));
    meta("sampler", "{\"bytes\":" + jint((long long)(n * 4)) + ",\"hops\":" + jint(g_s.hops) + ",\"residency_lines\":" +
         jint(kResLines) + ",\"untouched_lines\":" + jint((long long)free_lines.size()) + ",\"miss_cyc\":" + jint(kMissCyc) +
         ",\"seed\":\"0x5A3D\",\"warm_grid\":" + jint(g.gridA_warm) + "}");
    {   // SST R1: dependent clock-pair overhead, separate kernel before any walk
        const uint32_t reps = 1000;
        uint32_t* od = nullptr;
        CK(cudaMalloc((void**)&od, reps * sizeof(uint32_t)));
        Part& A = g.P.A;
        use(A);
        LAUNCH(A, k_clock_overhead_dep<<<1, 32, 0, A.s()>>>(reps, od, g_s.sink_d + 2));
        CU(cuStreamSynchronize(A.st));
        std::vector<uint32_t> oh(reps);
        CK(cudaMemcpy(oh.data(), od, reps * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaFree(od));
        std::vector<double> ohd(oh.begin(), oh.end());
        const double med = median(ohd);
        pairs_info("OVERHEAD", std::to_string((long long)med));
        meta("sampler_overhead", "{\"cyc_median\":" + jnum(med) + ",\"reps\":" + jint(reps) + "}");
    }
}
// One sampler rep: warm the buffer, (start be), walk, (stop be), residency_check.
static SRes sampler_rep(BeW* be, bool onset) {
    Part& A = g.P.A;
    Shared* h = g.M.h;
    use(A);
    LAUNCH(A, k_warm<<<g.gridA_warm, 256, 0, A.s()>>>(g_s.ca.d, g_s.ca.n, g_s.sink_d));
    CU(cuStreamSynchronize(A.st));
    h->walk_t0 = 0;
    if (be && pre_evict()) {   // SST T3 POS-eviction: be streams for meas_ms and stops BEFORE the walk
        be_start(*be); be_wait_started(*be);
        std::this_thread::sleep_for(std::chrono::microseconds((long)(meas_ms() * 1000)));
        be_stop(*be);
        be = nullptr;
        use(A);
        LAUNCH(A, k_concurrent_hops_dep<<<1, 32, 0, A.s()>>>(g_s.ca.d, (uint32_t)g_s.ca.n, g_s.hops, g_s.lat_d, g_s.sink_d,
               dA(&h->go), g_s.smid_d, dA(&h->walk_t0), g_s.gtl_d));
        CU(cuStreamSynchronize(A.st));
        goto after_walk;
    }
    if (be) { be_start(*be); if (!onset) be_wait_started(*be); }
    use(A);
    LAUNCH(A, k_concurrent_hops_dep<<<1, 32, 0, A.s()>>>(g_s.ca.d, (uint32_t)g_s.ca.n, g_s.hops, g_s.lat_d, g_s.sink_d,
           dA(&h->go), g_s.smid_d, dA(&h->walk_t0), g_s.gtl_d));
    CU(cuStreamSynchronize(A.st));
    if (be) be_stop(*be);
after_walk:
    use(A);
    LAUNCH(A, k_residency_dep<<<1, 32, 0, A.s()>>>(g_s.ca.d, g_s.off_d, kResLines, g_s.rlat_d, g_s.sink_d + 1));
    CU(cuStreamSynchronize(A.st));
    SRes r;
    r.lat.resize(g_s.hops); r.rlat.resize(kResLines);
    CK(cudaMemcpy(r.lat.data(), g_s.lat_d, g_s.hops * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r.rlat.data(), g_s.rlat_d, kResLines * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&r.smid, g_s.smid_d, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&r.g1, g_s.gtl_d, sizeof(u64), cudaMemcpyDeviceToHost));
    r.g0 = h->walk_t0;
    return r;
}
// Per-hop globaltimer estimate: walk span split in proportion to cumulative hop cycles.
static std::vector<u64> hop_times(const SRes& r) {
    std::vector<u64> t(r.lat.size());
    double tot = 0; for (uint32_t x : r.lat) tot += x;
    double cum = 0, span = (double)(r.g1 - r.g0);
    for (size_t h = 0; h < r.lat.size(); ++h) { t[h] = r.g0 + (u64)(span * (tot > 0 ? cum / tot : 0)); cum += r.lat[h]; }
    return t;
}
// be start unset (never stamped: 0 or the ~0 atomicMin init) or after the walk's last hop (amendment 3g).
static bool be_t0_set(const BeW& be) { return be.t0 != 0ull && be.t0 != ~0ull; }
static bool be_started_after(const BeW& be, const SRes& r) { return !be_t0_set(be) || be.t0 > r.g1; }
// ---- 14j liveness: be_busy_frac over the hp span from device-stamped GEMM intervals ----------
struct Live { double busy = 0; long n_overlap = 0; double gemm_equiv = 0; };
// busy = sum |GEMM interval ∩ [t0, t1]| / (t1 - t0); gemm_equiv = sum of each GEMM's overlapped fraction.
static Live be_busy(const std::vector<std::pair<u64, u64>>& iv, u64 t0, u64 t1) {
    Live L;
    if (t1 <= t0) return L;
    double s = 0;
    for (const auto& x : iv) {
        const u64 lo = std::max(x.first, t0), hi = std::min(x.second, t1);
        if (hi > lo) {
            s += (double)(hi - lo); ++L.n_overlap;
            if (x.second > x.first) L.gemm_equiv += (double)(hi - lo) / (double)(x.second - x.first);
        }
    }
    L.busy = s / (double)(t1 - t0);
    return L;
}
static void sampler_row(int rep, const char* phase, const SRes& r, const BeW* be, const std::string& note) {
    std::vector<u64> t = hop_times(r);
    u64 w0 = r.g0, w1 = r.g1;
    if (be && be->kind != BE_NONE && !pre_evict()) { w0 = be->t0; w1 = be->t1; }
    std::vector<uint32_t> in;
    for (size_t h = 0; h < r.lat.size(); ++h) if (t[h] >= w0 && t[h] <= w1) in.push_back(r.lat[h]);
    double med, p90; hit_stats(in, med, p90);
    Row row;
    row.i("block", rep).s("phase", phase).d("miss_frac", miss_share(r.rlat)).d("hit_med_cyc", med).d("hit_p90_cyc", p90)
       .d("inwin_miss_share", miss_share(in)).i("n_inwin", (long long)in.size()).i("n_hops", (long long)r.lat.size())
       .u("walk_ns", r.g1 - r.g0).i("smid", r.smid).u("t_hp_start_ns", r.g0).u("t_hp_stop_ns", r.g1).s("note", note);
    if (be && be->kind != BE_NONE) {
        be_row(row, *be);
        row.d("overlap", overlap_frac(r.g0, r.g1, be->t0, be->t1));
        row.i("be_after_walk", be_started_after(*be, r) ? 1 : 0);
        if (be->kind == BE_GEMM) {   // amendment 4c: descriptive in sampler / onset (no exclusion)
            const Live L = be_busy(be->iv, r.g0, r.g1);
            row.d("be_busy_frac", L.busy).i("gemms_overlapping_span", L.n_overlap).d("duty_on_frac", be->run_busy);
        }
    }
    emit(row);
    // SST F2: per-process latency histogram of the in-window hops, 10-cycle bins, hit/miss by kMissCyc
    static FILE* hf = nullptr;
    if (!hf) { hf = fopen((g.out + "/hist.csv").c_str(), "w"); if (hf) fprintf(hf, "block,phase,bin_lo_cyc,region,count\n"); }
    if (hf) {
        std::map<uint32_t, long> bins;
        for (uint32_t x : in) ++bins[x / 10u * 10u];
        for (const auto& kv : bins)
            fprintf(hf, "%d,%s,%u,%s,%ld\n", rep, phase, kv.first, kv.first >= kMissCyc ? "miss" : "hit", kv.second);
        fflush(hf);
    }
}
static void sampler_samples(int rep, const SRes& r, u64 tzero) {
    if (!g.samples || rep >= 10 || tzero == 0ull || tzero == ~0ull) return;   // never relative to an unset be start
    std::vector<u64> t = hop_times(r);
    for (size_t h = 0; h < r.lat.size(); ++h)
        fprintf(g.samples, "%d,%zu,%u,%u,%lld,%u,%s\n", rep, h, r.smid, r.lat[h], (long long)t[h] - (long long)tzero,
                g_s.line_of_hop[h], r.lat[h] > kMissCyc ? "miss" : "hit");
    fflush(g.samples);
}
static void open_samples() {
    std::string p = g.out + "/samples.csv";
    g.samples = fopen(p.c_str(), "w");
    if (!g.samples) usage("cannot write " + p);
    fprintf(g.samples, "rep,hop,smid,lat_cyc,t_ns,line_offset_bytes,class\n");
}

// =============================================================================================
// modes
// =============================================================================================
// sens / matched / real: ABABAB solo/co blocks of 20 hp launches.
// Second lever (amendment 2 section 11): streaming access-policy window on the be stream over the
// be's main buffer (stream footprint, or the GEMM weight), hitProp = missProp = streaming,
// hitRatio 1.0, clamped to accessPolicyMaxWindowSize. Independent of the hp persisting window (A).
static void setup_be_window(const std::string& mode, BeW& be) {
    g_base.s("be_window", mode);
    if (mode == "off") { meta("be_window", "{\"mode\":\"off\"}"); return; }
    void* base = nullptr; size_t req = 0; std::string what;
    if (be.kind == BE_STREAM) { base = be.sbuf; req = be.sbytes; what = "stream_footprint"; }
    else if (be.kind == BE_GEMM) { base = be.gw.gb.B; req = (size_t)be.sh.K * be.sh.N * 2; what = "gemm_weight"; }
    else usage("--be-window streaming needs a stream/small/large or cuBLAS be");
    size_t nb = std::min(req, g.window_max);
    if (nb == 0) pairs_assert_fatal("BE_WINDOW", false, "accessPolicyMaxWindowSize=0: cannot set a streaming window");
    Part& B = g.P.B;
    use(B);
    cudaStreamAttrValue a{};
    a.accessPolicyWindow.base_ptr = base;
    a.accessPolicyWindow.num_bytes = nb;
    a.accessPolicyWindow.hitRatio = 1.0f;
    a.accessPolicyWindow.hitProp = cudaAccessPropertyStreaming;
    a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CK(cudaStreamSetAttribute(B.s(), cudaStreamAttributeAccessPolicyWindow, &a));
    meta("be_window", "{\"mode\":\"streaming\",\"buffer\":" + jstr(what) + ",\"requested_bytes\":" + jint((long long)req) +
         ",\"clamped_bytes\":" + jint((long long)nb) + ",\"accessPolicyMaxWindowSize\":" + jint((long long)g.window_max) +
         ",\"hitRatio\":1.0,\"hitProp\":\"streaming\",\"missProp\":\"streaming\",\"stream\":\"B\"}");
    pairs_info("BE_WINDOW", "streaming " + what + " requested=" + std::to_string(req) + " clamped=" + std::to_string(nb));
}

// ---- 14j liveness (Live / be_busy are defined above sampler_row) ------------------------------
static bool live_valid(double busy, double duty_frac) { return busy >= 0.8 * duty_frac; }
// 17a (amendment 4c), duty < 100: judged per process. busy = sum over co blocks of |GEMM intervals ∩ hp span| /
// sum of hp spans >= 0.8 x realised on-fraction, AND every co block has >= 1 GEMM interval intersecting its span.
struct DutyAgg { double busy = NAN; bool all_blocks = true; bool valid = false; };
static DutyAgg duty_aggregate(const std::vector<Live>& L, const std::vector<double>& span_ns, double on_frac) {
    DutyAgg a;
    double s = 0, t = 0;
    for (size_t i = 0; i < L.size(); ++i) {
        s += L[i].busy * span_ns[i]; t += span_ns[i];
        if (L[i].n_overlap < 1) a.all_blocks = false;
    }
    a.busy = t > 0 ? s / t : NAN;
    a.valid = !L.empty() && std::isfinite(a.busy) && std::isfinite(on_frac) && a.all_blocks && live_valid(a.busy, on_frac);
    return a;
}

// --selftest: the 14j and 17a rules on synthetic intervals (no GPU needed); exit 0 iff every case passes.
static int selftest_17a() {
    // duty 25: GEMM k occupies [k*1000, k*1000 + 250]; realised on-fraction 0.25 (threshold 0.2)
    std::vector<std::pair<u64, u64>> d25;
    for (u64 k = 0; k < 10; ++k) d25.push_back({k * 1000, k * 1000 + 250});
    struct Case { const char* name; std::vector<std::pair<u64, u64>> spans; bool valid; double busy; int per_block_14j_fails; };
    const std::vector<Case> cs = {
        {"duty 25, two thin blocks (0.167) and one fat (0.333), aggregate 0.222 -> kept",
         {{250, 1750}, {0, 1500}, {300, 1800}}, true, 1000.0 / 4500.0, 2},
        {"duty 25, aggregate 0.274 but one co block with 0 GEMMs in its span -> excluded",
         {{0, 1500}, {0, 1500}, {300, 950}}, false, 1000.0 / 3650.0, 1},
        {"duty 25, every block thin (0.026), aggregate below 0.8 x 0.25 -> excluded",
         {{240, 1010}, {240, 1010}, {240, 1010}}, false, 20.0 / 770.0, 3},
    };
    int bad = 0;
    for (const auto& c : cs) {
        std::vector<Live> L; std::vector<double> sp;
        int f14j = 0;
        for (const auto& s : c.spans) {
            L.push_back(be_busy(d25, s.first, s.second)); sp.push_back((double)(s.second - s.first));
            f14j += !live_valid(L.back().busy, 0.25);
        }
        const DutyAgg a = duty_aggregate(L, sp, 0.25);
        const bool ok = a.valid == c.valid && std::fabs(a.busy - c.busy) < 1e-9 && f14j == c.per_block_14j_fails;
        printf("%s selftest 17a: %s: aggregate busy=%.4f all_blocks_have_gemm=%d valid=%d (per-block 14j would fail %d of %zu)\n",
               ok ? "PASS" : "FAIL", c.name, a.busy, (int)a.all_blocks, (int)a.valid, f14j, c.spans.size());
        bad += !ok;
    }
    return bad;
}
static int selftest() {
    struct Case { const char* name; std::vector<std::pair<u64, u64>> iv; u64 t0, t1; double duty; bool valid; double busy; };
    std::vector<std::pair<u64, u64>> b2b, d22, d15;
    for (u64 k = 0; k < 10; ++k) b2b.push_back({k * 100, k * 100 + 100});
    for (u64 k = 0; k < 10; ++k) { d22.push_back({k * 1000, k * 1000 + 220}); d15.push_back({k * 1000, k * 1000 + 150}); }
    const std::vector<Case> cs = {
        {"back-to-back GEMMs cover the hp span", b2b, 100, 900, 1.0, true, 1.0},
        {"0 GEMMs inside the hp span, completions after it", {{1000, 1100}, {1100, 1200}}, 100, 900, 1.0, false, 0.0},
        {"0 GEMMs inside the hp span, one before it", {{0, 90}}, 100, 900, 1.0, false, 0.0},
        {"one GEMM spans the whole hp span", {{0, 2000}}, 100, 900, 1.0, true, 1.0},
        {"half the span busy, duty 100", {{100, 500}}, 100, 900, 1.0, false, 0.5},
        {"duty 25 realised 0.25, busy 0.22 (>= 0.8 x 0.25)", d22, 0, 10000, 0.25, true, 0.22},
        {"duty 25 realised 0.25, busy 0.15 (< 0.8 x 0.25)", d15, 0, 10000, 0.25, false, 0.15},
    };
    int bad = 0;
    for (const auto& c : cs) {
        Live L = be_busy(c.iv, c.t0, c.t1);
        const bool v = live_valid(L.busy, c.duty);
        const bool ok = v == c.valid && std::fabs(L.busy - c.busy) < 1e-9;
        printf("%s selftest 14j: %s: busy=%.4f duty=%.2f valid=%d\n", ok ? "PASS" : "FAIL", c.name, L.busy, c.duty, (int)v);
        bad += !ok;
    }
    bad += selftest_17a();
    bad += selftest_t();   // T1-T4 verdicts incl. planted failures
    {   // MECH Step 2 twin: parameter rules and bytes in flight (host only; the kernels are checked by TWIN_CPU_REF/TWIN_CHECKSUM)
        struct TC { const char* name; TwinP p; bool ok; long long bif; };
        TwinP d; d.mode = 0;
        TwinP v8 = d; v8.vec = 8; TwinP v3 = d; v3.vec = 3; TwinP u3 = d; u3.u = 3; TwinP t33 = d; t33.t = 33; TwinP c0 = d; c0.c = 0;
        TwinP st = d; st.mode = 1; st.vec = 4; st.u = 8; st.c = 4; st.t = 128; TwinP nm = d; nm.mode = -1;
        const TC tc[] = {{"default gemv 16B u4 c2 t256", d, true, 2LL * 256 * 4 * 16}, {"vec 8", v8, true, 2LL * 256 * 4 * 8},
                         {"stream 4B u8 c4 t128", st, true, 4LL * 128 * 8 * 4}, {"vec 3 rejected", v3, false, 0}, {"unroll 3 rejected", u3, false, 0},
                         {"threads 33 rejected", t33, false, 0}, {"ctas 0 rejected", c0, false, 0}, {"mode -1 rejected", nm, false, 0}};
        for (const auto& c : tc) {
            const bool valid = twin_param_error(c.p, 4096).empty(), ok = valid == c.ok && (!c.ok || twin_bif_per_sm(c.p) == c.bif);
            printf("%s selftest twin: %s: valid=%d bif_per_sm=%lld\n", ok ? "PASS" : "FAIL", c.name, (int)valid, twin_bif_per_sm(c.p));
            bad += !ok;
        }
        TwinP big = d; big.vec = 16; big.u = 8;   // 8 x 32 x 16 = 4096 B divides 8192 (K 4096) but not 512 (tiny K 256)
        const bool okk = twin_param_error(big, 4096).empty() && !twin_param_error(big, 256).empty();
        printf("%s selftest twin: row-bytes divisibility (K 4096 ok, K 256 rejected)\n", okk ? "PASS" : "FAIL"); bad += !okk;
        for (int v : {4, 8, 16}) for (int u : {1, 2, 4, 8}) for (int m : {0, 1})
            if (!twin_fn(v, u, m)) { printf("FAIL selftest twin: no instance vec=%d u=%d mode=%d\n", v, u, m); ++bad; }
        for (int m : {0, 1}) if (!twin_fn(16, 16, m)) { printf("FAIL selftest twin: no instance vec=16 u=16 mode=%d\n", m); ++bad; }
        TwinP u16 = d; u16.u = 16; TwinP u16v8 = u16; u16v8.vec = 8;   // MECHX2a: U 16 only at 16 B (16 x 32 x 16 = 8192 B = one K 4096 row)
        const bool oku = twin_param_error(u16, 4096).empty() && !twin_param_error(u16v8, 4096).empty() && !twin_fn(8, 16, 0);
        printf("%s selftest twin: unroll 16 only at 16 B (vec 8 rejected, no instance)\n", oku ? "PASS" : "FAIL"); bad += !oku;
        printf("PASS selftest twin: 26 instances present\n");
    }
    printf("SELFTEST %s (%zu cases)\n", bad ? "FAIL" : "PASS", cs.size() + 3);
    return bad ? 3 : 0;
}

// ---- per-process cuBLAS confinement canary (section 15) -----------------------------------------
// 5 ms spin_log in A, one block per SM (dynamic shared memory > half an SM's forces <= 1 block per SM).
struct Canary { double span_ns = NAN; u64 lo = 0, hi = 0; std::set<unsigned> sm; };
static Canary canary_run() {
    Part& A = g.P.A;
    use(A);
    static unsigned* s = nullptr; static u64 *a = nullptr, *b = nullptr; static int dyn = 0;
    const int nb = (int)A.actual;
    if (!s) {
        CK(cudaMalloc(&s, nb * sizeof(unsigned))); CK(cudaMalloc(&a, nb * sizeof(u64))); CK(cudaMalloc(&b, nb * sizeof(u64)));
        int smem_sm = 0, optin = 0;
        CK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
        CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
        dyn = std::min(optin, smem_sm / 2 + 1024);
        CK(cudaFuncSetAttribute(spin_log, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    }
    LAUNCH(A, spin_log<<<nb, 128, dyn, A.s()>>>(s, a, b, (u64)(g.cpn_start * 5e6)));
    CU(cuStreamSynchronize(A.st));
    std::vector<unsigned> hs(nb); std::vector<u64> ha(nb), hb(nb);
    CK(cudaMemcpy(hs.data(), s, nb * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ha.data(), a, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    Canary c;
    c.lo = *std::min_element(ha.begin(), ha.end()); c.hi = *std::max_element(hb.begin(), hb.end());
    c.span_ns = (double)(c.hi - c.lo);
    c.sm.insert(hs.begin(), hs.end());
    return c;
}
static void canary_check(BeW& be, double& solo_rate) {
    std::set<unsigned> Aset(g.P.A.smids.begin(), g.P.A.smids.end());
    Canary c0 = canary_run();                       // canary alone
    const double on0 = be.on_ms_tot, off0 = be.off_ms_tot, gn0 = be.gemm_ns_tot, sn0 = be.span_ns_tot;
    const long cy0 = be.cycles_tot, st0 = be.stamps_tot, sp0 = be.spins_tot;
    be_start(be); be_wait_started(be);
    Canary c1 = canary_run();                       // canary while the be runs in B
    be_stop(be);
    be.on_ms_tot = on0; be.off_ms_tot = off0; be.cycles_tot = cy0; be.stamps_tot = st0;   // canary run not counted
    be.gemm_ns_tot = gn0; be.span_ns_tot = sn0; be.spins_tot = sp0;
    Live L = be_busy(be.iv, c1.lo, c1.hi);
    solo_rate = L.gemm_equiv / (c1.span_ns * 1e-9);
    const double ratio = c1.span_ns / c0.span_ns;
    char d[240];
    snprintf(d, sizeof d, "solo: %zu SMs span_ns=%.0f; with be: %zu SMs span_ns=%.0f ratio=%.4f; A has %zu SMs",
             c0.sm.size(), c0.span_ns, c1.sm.size(), c1.span_ns, ratio, Aset.size());
    pairs_assert("CANARY_SMIDS", c0.sm == Aset && c1.sm == Aset, d);
    // 17b: the span ratio is clock change (spin_log spins a fixed cycle count): descriptive, never an exclusion
    pairs_info("CANARY_SPAN", std::string(d) + " (descriptive, amendment 4c 17b)");
    meta("canary", "{\"solo_span_ns\":" + jnum(c0.span_ns) + ",\"co_span_ns\":" + jnum(c1.span_ns) + ",\"ratio\":" + jnum(ratio) +
         ",\"solo_sms\":" + jint((long long)c0.sm.size()) + ",\"co_sms\":" + jint((long long)c1.sm.size()) +
         ",\"smids_match_A\":" + std::string(c0.sm == Aset && c1.sm == Aset ? "true" : "false") +
         ",\"be_solo_busy_frac\":" + jnum(L.busy) + ",\"be_solo_gemms_per_s\":" + jnum(solo_rate) + "}");
}

// 16c: B-partition SM clock per block (amendment 4c). A 1-thread k_spin_until on B's second stream, launched
// AFTER the co-runner has signalled started (stream-ordered after chase's release stamp on the same stream),
// spinning until the hp block's closing stamp sets hp_done (2 s guard). It never blocks anything: the host only
// reads it after the co-runner has stopped, and it ends on hp_done (already set by then) or the guard. If the
// co-runner leaves no free slot in B (k_occupy at full occupancy), it runs only after the be stops: its logged
// start/end stamps and probeB_cover (|probe ∩ hp span| / hp span) show this.
static u64* g_clkB = nullptr;
static const u64 kProbeGuardNs = 2000000000ull;
struct ProbeB { double cpn = NAN; u64 t0 = 0, t1 = 0; bool guard = false; };
static void probeB_start() {
    use(g.P.B);
    if (!g_clkB) CK(cudaMalloc(&g_clkB, 5 * sizeof(u64)));
    LAUNCH(g.P.B, k_spin_until<<<1, 1, 0, (cudaStream_t)g.B2>>>(dB(&g.M.h->hp_done), kProbeGuardNs, g_clkB));
}
static ProbeB probeB_read() {
    use(g.P.B);
    CU(cuStreamSynchronize(g.B2));
    u64 c[5]; CK(cudaMemcpy(c, g_clkB, sizeof c, cudaMemcpyDeviceToHost));
    ProbeB p;
    p.t0 = c[0]; p.t1 = c[2]; p.guard = c[4] != 0;
    p.cpn = c[2] > c[0] ? (double)(c[3] - c[1]) / (double)(c[2] - c[0]) : NAN;
    return p;
}
// T1 third observer: k_spin_log on A's second stream during the hp block, 1 ms windows, ends at hp_done.
static u64* g_clkA = nullptr;
static void probeA_start() {
    use(g.P.A);
    if (!g_clkA) CK(cudaMalloc(&g_clkA, (kSpinHdr + 3 * kSpinLogCap) * sizeof(u64)));
    LAUNCH(g.P.A, k_spin_log<<<1, 1, 0, (cudaStream_t)g.A2>>>(dA(&g.M.h->hp_done), kProbeGuardNs, 1000000ull, g_clkA, kSpinLogCap));
}
static std::vector<u64> g_clkA_host;   // last spin log read back by probeA_read
static u64 g_gt_tick = ~0ull;   // CLK_GT_TICK_NS: min nonzero consecutive-%globaltimer delta over every spin this process
static void gt_tick_note(u64 t) { if (t && t < g_gt_tick) g_gt_tick = t; }
static void gt_tick_log(const char* src) {
    pairs_info("CLK_GT_TICK_NS", std::string("tick_ns=") + (g_gt_tick == ~0ull ? "none" : std::to_string(g_gt_tick)) + " source=" + src);
    meta("clk_gt_tick_ns", g_gt_tick == ~0ull ? std::string("null") : jint((long long)g_gt_tick));
}
static SpinA probeA_read(u64 t0, u64 t1, unsigned& sm) {
    use(g.P.A);
    CU(cuStreamSynchronize(g.A2));
    std::vector<u64> o(kSpinHdr + 3 * kSpinLogCap);
    CK(cudaMemcpy(o.data(), g_clkA, o.size() * sizeof(u64), cudaMemcpyDeviceToHost));
    sm = (unsigned)o[3];
    gt_tick_note(o[4]);
    g_clkA_host = o;   // kept for the informative CLK_SPIN_EARLY / CLK_SPIN_LATE split
    return spin_a_reduce(o.data(), kSpinLogCap, t0, t1);
}
static u64 mono_ns_now() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec; }
static void cold_start(double idle_s) {   // T1 positive control (see patch header in BUILD notes)
    Part& A = g.P.A;
    use(A);
    const unsigned cap = 1024;
    u64* o = nullptr; uint32_t* never = nullptr;
    CK(cudaMalloc(&o, (kSpinHdr + 3 * cap) * sizeof(u64)));
    CK(cudaMalloc(&never, sizeof(uint32_t)));
    CK(cudaMemset(never, 0, sizeof(uint32_t)));
    CK(cudaDeviceSynchronize());
    const u64 idle0 = mono_ns_now();
    std::this_thread::sleep_for(std::chrono::duration<double>(idle_s));   // no kernel: the GPU should reach its idle clock
    const u64 launch = mono_ns_now();
    LAUNCH(A, k_spin_log<<<1, 1, 0, A.s()>>>(never, 400000000ull, 1000000ull, o, cap));   // ends on its 400 ms guard
    CU(cuStreamSynchronize(A.st));
    std::vector<u64> h(kSpinHdr + 3 * cap);
    CK(cudaMemcpy(h.data(), o, h.size() * sizeof(u64), cudaMemcpyDeviceToHost));
    CK(cudaFree(o)); CK(cudaFree(never));
    gt_tick_note(h[4]);
    gt_tick_log("cold_spin");
    const unsigned n = (unsigned)std::min<u64>(h[1], cap);
    FILE* f = fopen((g.out + "/cold.csv").c_str(), "w");
    if (!f) pairs_assert_fatal("COLD_FILE", false, g.out + "/cold.csv");
    fprintf(f, "# idle0_mono_ns=%llu launch_mono_ns=%llu idle_s=%.3f windows=%u smid=%llu\nmono_end_ns,mhz\n",
            (unsigned long long)idle0, (unsigned long long)launch, idle_s, n, (unsigned long long)h[3]);
    for (unsigned w = 0; w < n; ++w) {
        const u64 ge = h[kSpinHdr + 3 * w], cy = h[kSpinHdr + 1 + 3 * w], ns = h[kSpinHdr + 2 + 3 * w];
        if (ns) fprintf(f, "%llu,%.3f\n", (unsigned long long)(launch + (ge - h[0])), 1000.0 * (double)cy / (double)ns);
    }
    fclose(f);
    pairs_assert_fatal("COLD_SPIN_SMID", smid_in((unsigned)h[3], g.P.A.smids), "smid=" + std::to_string(h[3]));
    pairs_assert("COLD_SPIN_WINDOWS", n >= 300, "windows=" + std::to_string(n) + " (400 ms guard, need >= 300)");
    meta("cold_start", "{\"idle_s\":" + jnum(idle_s) + ",\"idle0_mono_ns\":" + jint((long long)idle0) +
         ",\"launch_mono_ns\":" + jint((long long)launch) + ",\"windows\":" + jint(n) + "}");
}
static double mode_ab() {
    const bool pilot = g.mode == "pilot";   // PAIRS2: hygiene H1, H2, H4, H5 on; PAIRS1/SST modes unchanged
    if (arg("mem-check", "0") == "1") {   // PAIRS4 opt-in: GEMM A+B+D (hp x rotate K) + 32 MiB workspace each, before any work
        GemmShape sh; double need = 0; const int K = pilot ? std::stoi(arg("hp-rotate-b", "4")) : 1;
        if (gemm_named(arg("hp"), sh)) need += 2.0 * ((double)sh.M * sh.K + (double)sh.K * sh.N * std::max(K, 1) + (double)sh.M * sh.N) + kLtWorkspace;
        if (gemm_named(arg("be", "none"), sh)) need += 2.0 * ((double)sh.M * sh.K + (double)sh.K * sh.N + (double)sh.M * sh.N) + kLtWorkspace;
        need = 1.2 * need + 1024.0 * MiB;   // margin: x1.2 + 1024 MiB for CUDA context, cuBLAS handles, uncounted small buffers
        size_t fr = 0, tot = 0; use(g.P.A); CK(cudaMemGetInfo(&fr, &tot));
        meta("mem_check", "{\"need\":" + jnum(need) + ",\"free\":" + jnum((double)fr) + "}");
        if (need > (double)fr) { fprintf(stderr, "INSUFFICIENT_MEM need=%.0f free=%zu\n", need, fr); exit(3); }
    }
    if (has("cold-start")) cold_start(std::stod(arg("cold-start")));   // T1: before setup_hp and its warm-up
    HpW hp; setup_hp(hp, arg("hp"));
    if (pilot) setup_hp_rotate(hp, std::stoi(arg("hp-rotate-b", "4")));
    if (pilot) setup_persist_buf(arg("persist-buf", "none"), std::stod(arg("persist-mib", "4")), hp);
    BeW be; setup_be(be, arg("be", "none"), (uint32_t)std::stoi(arg("duty", "100")));
    setup_persist(arg("persist", "off"), std::stod(arg("P", "24")), hp.buf(), hp.bytes());
    setup_be_window(arg("be-window", "off"), be);
    if (be.kind == BE_STREAM || be.kind == BE_GEMM) {   // SST: be solo rate once per process (be's own slowdown, descriptive)
        be_start(be); be_wait_started(be);
        std::this_thread::sleep_for(std::chrono::microseconds((long)(meas_ms() * 1000)));
        be_stop(be);
        const double span = be.t1 > be.t0 ? (double)(be.t1 - be.t0) : NAN;
        meta("be_solo", "{\"gbps\":" + jnum(be.gbps()) + ",\"gemms_per_s\":" + jnum(be.kind == BE_GEMM ? be.count / span * 1e9 : NAN) + "}");
    }
    int nblocks = g.reps > 0 ? g.reps : 6;
    if (nblocks < 2 || nblocks % 2) usage("--reps for " + g.mode + " is the block count (even, >= 2)");
    Part& A = g.P.A;
    use(A);
    for (int i = 0; i < 5; ++i) hp_launch(hp);
    CU(cuStreamSynchronize(A.st));
    if (pilot) warmup_settle(hp);
    if (pilot && hp.rot > 1) {   // H1 check: first 8 B pointers advance every launch; A and D fixed
        std::string q;
        char b[32];
        for (const void* x : hp.seq) { snprintf(b, sizeof b, "%s\"%p\"", q.empty() ? "" : ",", x); q += b; }
        snprintf(b, sizeof b, "\"%p\"", (void*)hp.gw.gb.A); std::string a = b;
        snprintf(b, sizeof b, "\"%p\"", (void*)hp.gw.gb.D);
        meta("hp_rotate_seq", "{\"B_first8\":[" + q + "],\"A\":" + a + ",\"D\":" + std::string(b) + "}");
    }
    if (!hp.gemm && !hp.fma) {   // copy output check on the real buffers (first, middle, last 16 B)
        std::vector<uint4> y(3), x(3);
        size_t idx[3] = {0, hp.n16 / 2, hp.n16 - 1};
        for (int k = 0; k < 3; ++k) {
            CK(cudaMemcpy(&x[k], hp.X + idx[k], 16, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&y[k], hp.Y + idx[k], 16, cudaMemcpyDeviceToHost));
        }
        pairs_assert_fatal("HP_COPY_OUTPUT", memcmp(x.data(), y.data(), 3 * 16) == 0, hp.name);
    }
    FILE* lf = fopen((g.out + "/launches.csv").c_str(), "w");
    if (!lf) usage("cannot write launches.csv");
    fprintf(lf, "block,phase,launch,hp_ms,cta0_smid\n");
    double solo_rate = NAN;
    if (be.kind == BE_GEMM) { check_signal(); canary_check(be, solo_rate); }
    std::vector<double> solo, co, cpn_solo, cpn_co, cpnB_solo, cpnB_co, solo_cc, co_cc;
    double cpn_ref = NAN;   // 16c/16d: per-block clock correction relative to block 0 (solo), partition A clock
    int invalid = 0;
    const bool spinA = arg("clk-spin-a", "0") == "1";
    // T1 amendment 2026-11-29: --clk-burst N makes each block a burst of N back-to-back hp reps (no host gap) so the
    // spin's observation span holds >= 20 1 ms windows. Explicit only, spin on or off (spin0 controls must match spin1);
    // absent, the block stays kLaunchesPerBlock (unchanged for every non-T1 cell).
    const int nlaunch = has("clk-burst") ? std::stoi(arg("clk-burst")) : kLaunchesPerBlock;
    if (arg("nan-check", "0") == "1" && !hp.gemm) usage("--nan-check needs a cuBLAS hp");
    const bool nan_on = arg("nan-check", "0") == "1";
    if (nan_on) {   // C13: counter live, whole output written before timing, refill timing test (20 vs 20)
        Part& A = g.P.A;
        use(A);
        const unsigned long long nel = (unsigned long long)hp.gw.sh.M * hp.gw.sh.N;
        hp_nan_fill(hp, A);
        const unsigned long long c0 = hp_nonfinite(hp);
        pairs_assert_fatal("NAN_COUNTER_LIVE", c0 == nel, "after fill nonfinite=" + std::to_string(c0) + " of " + std::to_string(nel));
        hp_nan_fill(hp, A);
        if (!plant_is("nan_before")) hp_launch(hp);   // smoke: output never written
        const unsigned long long c1 = hp_nonfinite(hp);
        pairs_assert_fatal("NAN_BEFORE_TIMING", nan_check(c1, true), "nonfinite=" + std::to_string(c1) + " of " + std::to_string(nel));
        std::vector<double> tw, to;
        for (int k = 0; k < 40; ++k) { BlockRes q = hp_block(hp, 2, k & 1); (k & 1 ? tw : to).push_back(q.t[1]); }
        char d[200];
        snprintf(d, sizeof d, "last-launch median_ms refill=%.5f none=%.5f (20 each, tol max(2 IQR, 1%%))", qtile(tw, 0.5), qtile(to, 0.5));
        pairs_assert("NAN_REFILL_TIMING", refill_ok(tw, to), d);
    }
    std::vector<Live> liveL; std::vector<double> liveSpan;   // 17a: per-process aggregation (duty < 100)
    for (int b = 0; b < nblocks; ++b) {
        check_signal();
        const bool isco = b & 1;
        g.M.h->hp_done = 0u;
        if (isco) { be_start(be); be_wait_started(be); }
        probeB_start();   // after the be has signalled started; ends at this block's hp_done
        if (spinA && !plant_is("spin_starve")) probeA_start();   // T1: spin on A DURING the block; ends at this block's hp_done
        const u64 mono_b = mono_ns_now();   // T1: CLOCK_MONOTONIC at block start (fast-NVML alignment)
        BlockRes r = hp_block(hp, nlaunch, nan_on && b == nblocks - 1);
        if (spinA && plant_is("spin_starve")) probeA_start();   // smoke: spin launched after the block (starved)
        if (isco) be_stop(be);
        const ProbeB pb = probeB_read();
        SpinA sa;
        unsigned sa_sm = 0;
        if (spinA) {
            sa = probeA_read(r.t0, r.t1, sa_sm);
            char d[200];
            snprintf(d, sizeof d, "block=%d smid=%u windows_in_span=%d cover=%.3f guard=%d", b, sa_sm, sa.n_in, sa.cover, (int)sa.guard);
            pairs_assert_fatal("CLK_SPIN_A_SMID", smid_in(sa_sm, plant_is("spin_smid") ? std::vector<unsigned>{} : g.P.A.smids), d);
            pairs_assert("CLK_SPIN_A_VALID", sa.valid, d);
            // Informative only (no verdict, no scorer): spin clock during burst reps 1-20 vs 21-end. The split time is
            // t0 + the event-timed duration of reps 1-20 (device gap between reps ~0.4 us, rep_gap.py on RW data).
            if (nlaunch > 20 && !g_clkA_host.empty()) {
                double ms20 = 0; for (int i = 0; i < 20; ++i) ms20 += r.t[i];
                const u64 split = r.t0 + (u64)(ms20 * 1e6);
                const SpinA e = spin_a_reduce(g_clkA_host.data(), kSpinLogCap, r.t0, split);
                const SpinA l = spin_a_reduce(g_clkA_host.data(), kSpinLogCap, split, r.t1);
                char de[160], dl[160];
                snprintf(de, sizeof de, "block=%d %s reps=1-20 windows=%d cpn_med=%.4f", b, isco ? "co" : "solo", e.n_in, e.cpn_med);
                snprintf(dl, sizeof dl, "block=%d %s reps=21-%d windows=%d cpn_med=%.4f", b, isco ? "co" : "solo", nlaunch, l.n_in, l.cpn_med);
                pairs_info("CLK_SPIN_EARLY", de);
                pairs_info("CLK_SPIN_LATE", dl);
            }
        }
        if (nan_on && b == nblocks - 1) {
            if (plant_is("nan_after")) { use(g.P.A); hp_nan_fill(hp, g.P.A); }   // smoke: output left NaN; A current, as for the measured kernels
            const unsigned long long c2 = hp_nonfinite(hp);
            pairs_assert_fatal("NAN_AFTER_CORUN", nan_check(c2, true), "block=" + std::to_string(b) + (isco ? " co" : " solo") + " nonfinite=" + std::to_string(c2));
        }
        r.cpnB = pb.cpn;
        if (pb.guard) pairs_info("PROBE_B_GUARD", "block=" + std::to_string(b) + " B clock probe ended on its 2 s guard");
        (isco ? cpn_co : cpn_solo).push_back(r.cpn);
        (isco ? cpnB_co : cpnB_solo).push_back(r.cpnB);
        if (b == 0) cpn_ref = r.cpn;
        const double med_cc = r.med * r.cpn / cpn_ref;   // time at block 0's SM clock
        (isco ? co_cc : solo_cc).push_back(med_cc);
        for (int i = 0; i < nlaunch; ++i)
            fprintf(lf, "%d,%s,%d,%.6f,%s\n", b, isco ? "co" : "solo", i, r.t[i], r.smid.empty() ? "" : std::to_string(r.smid[i]).c_str());
        Row row;
        row.i("block", b).s("phase", isco ? "co" : "solo").i("n_launch", nlaunch).d("hp_ms_median", r.med)
           .d("hp_ms_min", r.mn).d("hp_ms_max", r.mx).u("t_hp_start_ns", r.t0).u("t_hp_stop_ns", r.t1)
           .d("sm_cyc_per_ns", r.cpn).d("sm_cyc_per_ns_B", r.cpnB).d("hp_ms_clockcorr", med_cc)
           .d("page_tail_frac", r.page_tail).d("page_lat_med_cyc", r.page_med)
           .u("probeB_t0_ns", pb.t0).u("probeB_t1_ns", pb.t1).d("probeB_cover", overlap_frac(r.t0, r.t1, pb.t0, pb.t1));
        if (spinA) row.d("clkA_spin_cpn", sa.cpn_med).d("clkA_spin_min", sa.cpn_min).d("clkA_spin_cover", sa.cover)
                      .i("clkA_spin_n", sa.n_in).i("clkA_spin_smid", sa_sm).u("mono_hp_start_ns", mono_b);
        if (pilot) row.d("page_lat_med_ns", r.page_med / r.cpn);   // H5
        if (isco && be.kind != BE_NONE) {
            double ov = overlap_frac(r.t0, r.t1, be.t0, be.t1);   // cuBLAS: be.t0/t1 are the GEMM intervals (14j)
            row.d("overlap", ov);
            be_row(row, be);
            char d[160]; snprintf(d, sizeof d, "block=%d overlap=%.4f", b, ov);
            pairs_assert("G4_OVERLAP", ov >= 0.90, d);
            if (be.kind == BE_GEMM) {
                Live L = be_busy(be.iv, r.t0, r.t1);
                // realised on-fraction (14l) from device stamps: GEMM time / the be's GEMM run span; period = span / off-phases
                const double on_frac = be.run_busy;
                const double period_us = (be.duty < 100 && be.spins > 0) ? (double)(be.t1 - be.t0) / be.spins / 1e3 : NAN;
                liveL.push_back(L); liveSpan.push_back((double)(r.t1 - r.t0));
                char lv[240];
                bool valid;
                if (be.duty >= 100) {   // 14j: per block
                    valid = std::isfinite(on_frac) && live_valid(L.busy, on_frac);
                    snprintf(lv, sizeof lv, "block=%d be_busy_frac=%.4f realised_on_frac=%.4f (need >= 0.8x) gemms_overlapping_span=%ld",
                             b, L.busy, on_frac, L.n_overlap);
                    pairs_assert("GEMM_LIVENESS", valid, lv);   // an invalid co block excludes the process
                } else {                // 17a: per block only ">= 1 GEMM interval in the hp span"; busy judged per process
                    valid = L.n_overlap >= 1;
                    snprintf(lv, sizeof lv, "block=%d gemms_overlapping_span=%ld (need >= 1; busy judged per process, 17a) be_busy_frac=%.4f",
                             b, L.n_overlap, L.busy);
                    pairs_assert("GEMM_LIVENESS_BLOCK", valid, lv);
                }
                invalid += !valid;
                row.i("gemms_overlapping_span", L.n_overlap).d("be_busy_frac", L.busy).i("be_valid", valid ? 1 : 0)
                   .d("be_gemms_per_s", L.gemm_equiv / ((double)(r.t1 - r.t0) * 1e-9)).d("duty_on_frac", on_frac)
                   .d("duty_period_us", period_us).i("stamps", be.stamps);
            }
        }
        emit(row);
        (isco ? co : solo).push_back(r.med);
    }
    if (spinA) gt_tick_log("t1_blocks");
    fclose(lf);
    double sd = median(co) / median(solo) - 1.0;
    double clk_ratio = median(cpn_co) / median(cpn_solo);
    const double clk_ratio_B = median(cpnB_co) / median(cpnB_solo);
    const double sd_cc = median(co_cc) / median(solo_cc) - 1.0;   // 16c/16d: slowdown with per-block clock correction
    // liveness verdict for the process: duty 100 = every block passed 14j; duty < 100 = the 17a aggregate
    const double on_proc = be.span_ns_tot > 0 ? be.gemm_ns_tot / be.span_ns_tot : NAN;   // realised on-fraction (co blocks)
    DutyAgg agg;
    bool live_ok = invalid == 0;
    if (be.kind == BE_GEMM && (be.duty < 100 || pilot)) {
        agg = duty_aggregate(liveL, liveSpan, on_proc);
        if (be.duty < 100) live_ok = agg.all_blocks;   // 4c note: only a co block with zero GEMMs in its span excludes
        char lv[240];
        snprintf(lv, sizeof lv, "process: aggregate be_busy_frac=%.4f over %zu co blocks, realised_on_frac=%.4f (need >= 0.8x), "
                 "every block has a GEMM in its span=%d (17a)", agg.busy, liveL.size(), on_proc, (int)agg.all_blocks);
        pairs_info(std::string("GEMM_LIVENESS_AGGREGATE_") + (agg.valid ? "MET" : "BELOW"), std::string(lv) + " (descriptive, 4c note)");
    }
    Row s;
    s.s("phase", "summary").d("hp_ms_median", median(co)).d("slowdown", sd).d("sm_cyc_per_ns", median(cpn_co))
     .d("slowdown_clockcorr", sd_cc).d("clock_ratio_A", clk_ratio).d("clock_ratio_B", clk_ratio_B).d("hp_ms_clockcorr", median(co_cc))
     .s("note", "hp_ms_median=median(co block medians); solo_ms=" + std::to_string(median(solo)) +
                "; sm_cyc_per_ns co/solo=" + std::to_string(clk_ratio) +
                (be.kind == BE_GEMM ? "; be_solo_gemms_per_s=" + std::to_string(solo_rate) + "; invalid_co_blocks=" + std::to_string(invalid) +
                 (be.duty < 100 ? "; liveness judged per process (17a)" : "; liveness judged per block (14j)") : ""));
    if (be.kind == BE_GEMM) {
        s.i("be_valid", live_ok ? 1 : 0).d("duty_on_frac", on_proc);
        if (be.duty < 100 || pilot) s.d("be_busy_frac", agg.busy);   // H4: span-weighted at every duty (pilot)
    }
    emit(s);
    pairs_info("SLOWDOWN", std::to_string(sd) + " clockcorr=" + std::to_string(sd_cc) + " clock_ratio_co_over_solo A=" +
               std::to_string(clk_ratio) + " B=" + std::to_string(clk_ratio_B));
    if (be.kind == BE_GEMM) {
        const double on = be.on_ms_tot, off = be.off_ms_tot;
        meta("duty_realised", "{\"target_pct\":" + jint(be.duty) + ",\"on_frac\":" + jnum(be.span_ns_tot > 0 ? be.gemm_ns_tot / be.span_ns_tot : NAN) +
             ",\"period_ns\":" + jnum(be.spins_tot ? be.span_ns_tot / be.spins_tot : NAN) + ",\"off_phases\":" + jint(be.spins_tot) +
             ",\"event_on_frac\":" + jnum(on + off > 0 ? on / (on + off) : NAN) + ",\"cycles\":" + jint(be.cycles_tot) +
             ",\"planned_period_ns\":" + jnum(be.n_on * be.t_gemm_ns + (double)be.off_ns) + ",\"n_on\":" + jint(be.n_on) + "}");
        meta("liveness", std::string("{\"rule\":") + (be.duty < 100 ?
                 "\"per process: sum |GEMM ∩ hp spans| / sum hp spans >= 0.8 x realised on-fraction, >= 1 GEMM in every co block's span (17a)\"" :
                 "\"per block: be_busy_frac >= 0.8 x realised on-fraction (14j)\"") +
             ",\"valid\":" + (live_ok ? "true" : "false") + ",\"realised_on_frac\":" + jnum(on_proc) +
             ",\"aggregate_busy_frac\":" + jnum(agg.busy) + ",\"invalid_co_blocks\":" + jint(invalid) +
             ",\"stamp_kernels\":" + jint(be.stamps_tot) + ",\"be_solo_gemms_per_s\":" + jnum(solo_rate) + "}");
        pairs_info("GEMM_STAMPS", "stamp kernels launched by the cuBLAS thread: " + std::to_string(be.stamps_tot));
    }
    meta("slowdown", "{\"slowdown\":" + jnum(sd) + ",\"solo_ms\":" + jnum(median(solo)) + ",\"co_ms\":" + jnum(median(co)) +
         ",\"sm_cyc_per_ns_solo\":" + jnum(median(cpn_solo)) + ",\"sm_cyc_per_ns_co\":" + jnum(median(cpn_co)) +
         ",\"slowdown_clockcorr\":" + jnum(sd_cc) + ",\"clock_ratio_A\":" + jnum(clk_ratio) + ",\"clock_ratio_B\":" + jnum(clk_ratio_B) +
         ",\"clockcorr_ref\":\"partition A SM clock of block 0 (solo); per-block time x clock / ref\"}");
    return sd;
}

// PAIRS2 P3 T0: cuBLAS be alone (B or ALL via --be-ctx), no hp; blocks A-held (k_hold) / A-idle in shuffled order;
// per block the median be per-call time over n GEMMs (device events on the be stream).
static void mode_t0() {
    BeW be; setup_be(be, arg("be"), 100);
    hold_init();
    int nblocks = g.reps > 0 ? g.reps : 8;
    if (nblocks < 2 || nblocks % 2) usage("--reps for t0 is the block count (even, >= 2)");
    std::vector<int> held(nblocks, 0);
    for (int b = 0; b < nblocks / 2; ++b) held[b] = 1;
    const unsigned seed = std::random_device{}();
    std::mt19937 rng(seed);
    std::shuffle(held.begin(), held.end(), rng);
    const int n = g.tiny ? 5 : 20;
    gemm_time_ms(be.gw, n);   // warm
    std::vector<double> th, ti;
    for (int b = 0; b < nblocks; ++b) {
        check_signal();
        if (held[b]) hold_start();
        const double t = gemm_time_ms(be.gw, n);
        if (held[b]) hold_stop();
        (held[b] ? th : ti).push_back(t);
        Row row;
        row.i("block", b).s("phase", held[b] ? "held" : "idle").s("a_state", held[b] ? "held" : "idle").i("n_launch", n).d("be_call_ms", t);
        emit(row);
    }
    const double ratio = median(ti) / median(th);
    Row s;
    s.s("phase", "summary").d("be_call_ms", median(th)).s("note", "t0_ratio=t_be(idle)/t_be(held)=" + std::to_string(ratio) +
                                                            "; idle_ms=" + std::to_string(median(ti)));
    emit(s);
    meta("t0", "{\"ratio_idle_over_held\":" + jnum(ratio) + ",\"held_ms\":" + jnum(median(th)) + ",\"idle_ms\":" + jnum(median(ti)) +
         ",\"seed\":" + jint(seed) + ",\"be_ctx\":" + jstr(arg("be-ctx", "b")) + ",\"n_per_block\":" + jint(n) + "}");
    pairs_info("T0", "ratio=" + std::to_string(ratio));
}

// gate_isolation (G11, amendment 2 section 13): hp copy16 in A, ABABAB with k_occupy saturating B;
// PASS iff |slowdown| <= 5%. Writes gate.txt (exit 0 either way; the runner acts on it).
static void mode_gate_isolation() {
    g.kv["hp"] = "copy16";
    g.kv["be"] = "occupy";
    g_base.s("hp", "copy16").s("be", "occupy");
    double sd = mode_ab();
    bool pass = std::isfinite(sd) && std::fabs(sd) <= 0.05;
    char d[160]; snprintf(d, sizeof d, "slowdown=%.4f limit=0.05 (hp copy16 in A, k_occupy saturating B)", sd);
    FILE* f = fopen((g.out + "/gate.txt").c_str(), "w");
    if (f) { fprintf(f, "G11 %s %s\n", pass ? "PASS" : "FAIL", d); fclose(f); }
    pairs_info(std::string("G11_GATE_") + (pass ? "PASS" : "FAIL"), d);
    meta("gate_G11", "{\"pass\":" + std::string(pass ? "true" : "false") + ",\"slowdown\":" + jnum(sd) + "}");
}

static void mode_sampler_like(const std::string& be_name, bool onset) {
    BeW be; setup_be(be, be_name, (uint32_t)std::stoi(arg("duty", "100")));
    sampler_init();
    if (g.mode == "persist") setup_persist("real", std::stod(arg("P", "24")), g_s.ca.d, g_s.ca.n * 4);
    else setup_persist("off", 0, nullptr, 0);
    open_samples();
    int reps = g.reps > 0 ? g.reps : 30;
    (void)sampler_rep(nullptr, false);   // warm-up rep (code, TLB), not recorded
    if (onset) {
        SRes w = sampler_rep(nullptr, false);
        u64 W = w.g1 - w.g0;
        be.onset = true;
        be.delay_ns = (u64)(0.3 * (double)W);
        meta("onset", "{\"W_ns\":" + jint((long long)W) + ",\"delay_ns\":" + jint((long long)be.delay_ns) + "}");
        sampler_row(-1, "solo_W", w, nullptr, "W_ns=" + std::to_string(W));
        int late = 0;
        for (int r = 0; r < reps; ++r) {
            check_signal();
            SRes c = sampler_rep(&be, true);
            const bool after = be_started_after(be, c);
            sampler_row(r, "co", c, &be, std::string("delay_ns=") + std::to_string(be.delay_ns) + (after ? "; be_after_walk: excluded from onset curves" : ""));
            if (after) { ++late; pairs_info("ONSET_BE_AFTER_WALK", "rep=" + std::to_string(r) + " flagged, no samples"); }
            else sampler_samples(r, c, be.t0);   // time zero = be's first stamp
        }
        meta("onset_be_after_walk_reps", jint(late));
        return;
    }
    for (int r = 0; r < reps; ++r) {
        check_signal();
        SRes s = sampler_rep(nullptr, false);
        sampler_row(r, "solo", s, nullptr, "");
        if (be.kind == BE_NONE) continue;
        SRes c = sampler_rep(&be, false);
        sampler_row(r, "co", c, &be, "");
        double ov = overlap_frac(c.g0, c.g1, be.t0, be.t1);
        char d[160]; snprintf(d, sizeof d, "rep=%d overlap=%.4f", r, ov);
        if (!pre_evict()) pairs_assert("G4_OVERLAP", ov >= 0.90, d);   // SST T3 POS: be ran before the walk by design
        sampler_samples(r, c, be.t0);
    }
}

// footprint_sweep: stream be alone in B; rate and residency per footprint; writes pair.json.
static std::vector<uint32_t> residency_B(BeW& b) {
    Part& B = g.P.B;
    use(B);
    static uint32_t *off_d = nullptr, *lat_d = nullptr, *sink_d = nullptr;
    if (!off_d) {
        CK(cudaMalloc((void**)&off_d, kResLines * 4));
        CK(cudaMalloc((void**)&lat_d, kResLines * 4));
        CK(cudaMalloc((void**)&sink_d, 4));
    }
    size_t lines = b.sbytes / 128;
    std::mt19937 rng((uint32_t)lines * 2654435761u);
    std::vector<uint32_t> off(kResLines);
    if (lines >= kResLines) {
        std::vector<uint32_t> all(lines);
        std::iota(all.begin(), all.end(), 0u);
        std::shuffle(all.begin(), all.end(), rng);
        for (uint32_t i = 0; i < kResLines; ++i) off[i] = all[i] * 32u;
    } else {
        for (uint32_t i = 0; i < kResLines; ++i) off[i] = (uint32_t)(rng() % lines) * 32u;   // --tiny only
    }
    CK(cudaMemcpyAsync(off_d, off.data(), kResLines * 4, cudaMemcpyHostToDevice, B.s()));
    LAUNCH(B, k_residency_dep<<<1, 32, 0, B.s()>>>((const uint32_t*)b.sbuf, off_d, kResLines, lat_d, sink_d));
    CU(cuStreamSynchronize(B.st));
    std::vector<uint32_t> lat(kResLines);
    CK(cudaMemcpy(lat.data(), lat_d, kResLines * 4, cudaMemcpyDeviceToHost));
    return lat;
}
static double stream_measure(BeW& b, double ms) {
    be_start(b);
    be_wait_started(b);
    std::this_thread::sleep_for(std::chrono::microseconds((long long)(ms * 1000)));
    be_stop(b);
    return b.gbps();
}
static double stream_rate(BeW& b, int n, double ms) {
    std::vector<double> v;
    for (int i = 0; i < n; ++i) { check_signal(); v.push_back(stream_measure(b, ms)); }
    return median(v);
}
static uint32_t find_throttle(BeW& b, double target, const char* tag) {
    double ms = meas_ms() * 0.5;
    b.throttle = 0;
    uint32_t lo = 0, hi = 64;
    while (true) {
        b.throttle = hi;
        double r = stream_rate(b, 3, ms);
        pairs_info(std::string("THROTTLE_SEARCH_") + tag, "throttle=" + std::to_string(hi) + " gbps=" + std::to_string(r));
        if (r <= target || hi >= (1u << 20)) break;
        lo = hi; hi *= 2;
    }
    for (int it = 0; it < 16 && hi - lo > 1; ++it) {
        uint32_t mid = lo + (hi - lo) / 2;
        b.throttle = mid;
        double r = stream_rate(b, 3, ms);
        pairs_info(std::string("THROTTLE_SEARCH_") + tag, "throttle=" + std::to_string(mid) + " gbps=" + std::to_string(r));
        if (r > target) lo = mid; else hi = mid;
    }
    b.throttle = lo; double rl = stream_rate(b, 3, ms);
    b.throttle = hi; double rh = stream_rate(b, 3, ms);
    uint32_t pick = std::fabs(rl - target) <= std::fabs(rh - target) ? lo : hi;
    b.throttle = pick;
    return pick;
}
static void mode_footprint_sweep() {
    const double sizes[] = {2, 4, 8, 16, 24, 32, 40, 48};
    int nmeas = g.reps > 0 ? g.reps : 5;
    setup_persist("off", 0, nullptr, 0);
    BeW b; b.name = "stream_sweep";
    b.sbytes = stream_bytes(48);
    be_alloc_stream(b);
    std::map<double, double> gbps, miss;
    std::map<double, std::vector<uint32_t>> lat;
    for (double S : sizes) {
        b.sbytes = stream_bytes(S); b.ntiles = b.sbytes / kTileBytes; b.throttle = 0;
        double r = stream_rate(b, nmeas, meas_ms());
        lat[S] = residency_B(b);                 // right after the last measurement stopped
        gbps[S] = r; miss[S] = miss_share(lat[S]);
        double med, p90; hit_stats(lat[S], med, p90);
        Row row;
        row.i("block", (long long)S).s("phase", "sweep").s("be", "stream" + std::to_string((int)S)).d("S_MiB", (double)b.sbytes / MiB)
           .d("be_gbps", r).d("miss_frac", miss[S]).d("hit_med_cyc", med).d("hit_p90_cyc", p90).i("throttle_cyc", 0)
           .u("t_be_start_ns", b.t0).u("t_be_stop_ns", b.t1);
        emit(row);
    }
    double large = 0;
    for (double S : sizes) if (S >= 4 && miss[S] <= 0.01) large = S;
    double small = 2;
    uint32_t th_s = 0, th_l = 0;
    bool throttled = false;
    double gs = NAN, gl = NAN, ms_s = NAN, ms_l = NAN, ks = NAN;
    if (large > 0) {
        double ratio = gbps[large] / gbps[small];
        BeW bs, bl;             // share b's buffer; footprint differs by ntiles
        for (BeW* x : {&bs, &bl}) {
            x->kind = BE_STREAM; x->sbuf = b.sbuf; x->ssink = b.ssink; x->sout = b.sout;
        }
        bs.name = "small"; bl.name = "large";
        bs.sbytes = stream_bytes(small); bs.ntiles = bs.sbytes / kTileBytes;
        bl.sbytes = stream_bytes(large); bl.ntiles = bl.sbytes / kTileBytes;
        if (std::fabs(ratio - 1.0) > 0.01) {
            throttled = true;
            double target = 0.95 * std::min(gbps[small], gbps[large]);
            pairs_info("PAIR_THROTTLE", "unthrottled small=" + std::to_string(gbps[small]) + " large=" +
                       std::to_string(gbps[large]) + " target=" + std::to_string(target));
            th_s = find_throttle(bs, target, "small");
            th_l = find_throttle(bl, target, "large");
        }
        bs.throttle = th_s; bl.throttle = th_l;
        gs = stream_rate(bs, nmeas, meas_ms()); std::vector<uint32_t> ls = residency_B(bs);
        gl = stream_rate(bl, nmeas, meas_ms()); std::vector<uint32_t> ll = residency_B(bl);
        ms_s = miss_share(ls); ms_l = miss_share(ll); ks = ks_distance(ls, ll);
        const char* nm[2] = {"final_small", "final_large"};
        BeW* bb[2] = {&bs, &bl};
        double gg[2] = {gs, gl}, mm[2] = {ms_s, ms_l};
        std::vector<uint32_t>* LL[2] = {&ls, &ll};
        for (int k = 0; k < 2; ++k) {
            double med, p90; hit_stats(*LL[k], med, p90);
            Row row;
            row.i("block", 100 + k).s("phase", nm[k]).s("be", k ? "large" : "small").d("S_MiB", (double)bb[k]->sbytes / MiB)
               .d("be_gbps", gg[k]).d("miss_frac", mm[k]).d("hit_med_cyc", med).d("hit_p90_cyc", p90)
               .i("throttle_cyc", bb[k]->throttle).s("note", "ks=" + std::to_string(ks));
            emit(row);
        }
    }
    bool rate_ok = std::isfinite(gs) && std::fabs(gl / gs - 1.0) <= 0.01;
    bool res_ok = std::isfinite(ms_s) && ms_s <= 0.01 && ms_l <= 0.01;
    bool valid = large > 0 && rate_ok && res_ok;
    std::string sw = "[";
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        double S = sizes[i];
        sw += std::string(i ? "," : "") + "{\"S_MiB\":" + jnum(S) + ",\"bytes\":" + jint((long long)stream_bytes(S)) +
              ",\"gbps\":" + jnum(gbps[S]) + ",\"miss_frac\":" + jnum(miss[S]) + "}";
    }
    sw += "]";
    std::string pj = "{\n  \"valid\": " + std::string(valid ? "true" : "false") +
        ",\n  \"rate_within_1pct\": " + (rate_ok ? "true" : "false") + ",\n  \"residency_99pct_both\": " + (res_ok ? "true" : "false") +
        ",\n  \"small_MiB\": " + jnum(small) + ",\n  \"large_MiB\": " + jnum(large) +
        ",\n  \"small_bytes\": " + jint((long long)stream_bytes(small)) + ",\n  \"large_bytes\": " + jint(large > 0 ? (long long)stream_bytes(large) : 0) +
        ",\n  \"throttled\": " + (throttled ? "true" : "false") +
        ",\n  \"small_throttle_cyc\": " + jint(th_s) + ",\n  \"large_throttle_cyc\": " + jint(th_l) +
        ",\n  \"small_gbps\": " + jnum(gs) + ",\n  \"large_gbps\": " + jnum(gl) + ",\n  \"rate_ratio\": " + jnum(gl / gs) +
        ",\n  \"small_miss_frac\": " + jnum(ms_s) + ",\n  \"large_miss_frac\": " + jnum(ms_l) +
        ",\n  \"ks_distance\": " + jnum(ks) + ",\n  \"ks_flag\": " + ((std::isfinite(ks) && ks > 0.05) ? "true" : "false") +
        ",\n  \"tiny\": " + (g.tiny ? "true" : "false") + ",\n  \"binhash\": " + jstr(arg("binhash")) +
        ",\n  \"sweep\": " + sw + "\n}\n";
    FILE* f = fopen((g.out + "/pair.json").c_str(), "w");
    if (!f) usage("cannot write pair.json");
    fputs(pj.c_str(), f); fclose(f);
    FILE* gt = fopen((g.out + "/gate.txt").c_str(), "w");
    if (gt) { fprintf(gt, "PAIR %s large_MiB=%g rate_ratio=%.4f ks=%.4f\n", valid ? "VALID" : "INVALID", large, gl / gs, ks); fclose(gt); }
    meta("pair_json", pj.substr(0, pj.size() - 1));
    pairs_info("PAIR", std::string(valid ? "valid" : "invalid") + " large_MiB=" + std::to_string(large));
}

// 16b: GEMM timing in B with a 1-thread k_spin on B's second stream running alongside, so B's SM clock
// (clock64 / globaltimer) is sampled during the GEMMs.
static double gemm_time_clk(GemmW& w, int n, double est_ms, double& cpn) {
    Part& B = g.P.B;
    use(B);
    static u64* d = nullptr;
    if (!d) CK(cudaMalloc(&d, 4 * sizeof(u64)));
    LAUNCH(B, k_spin<<<1, 1, 0, (cudaStream_t)g.B2>>>((u64)(0.9 * est_ms * 1e6 * n), d));
    const double t = gemm_time_ms(w, n);
    use(B);
    CU(cuStreamSynchronize(g.B2));
    u64 c[4]; CK(cudaMemcpy(c, d, sizeof c, cudaMemcpyDeviceToHost));
    cpn = (double)(c[3] - c[1]) / (double)(c[2] - c[0]);
    return t;
}
// gate_cublas (G2)
static void mode_gate_cublas() {
    Part &A = g.P.A, &B = g.P.B, &ALL = g.P.ALL;
    setup_persist("off", 0, nullptr, 0);
    GemmShape sh; gemm_named("gemm8192", sh);
    int n = g.reps > 0 ? g.reps : 20;
    GemmW wB, wAll;            // same shape, same --blas path (cuBLASLt: one plan shared by both contexts)
    gemm_setup(wB, B, sh);
    gemm_setup(wAll, ALL, sh);
    double tB = gemm_time_ms(wB, n);
    double tAll = gemm_time_ms(wAll, n);
    double cpn_B = NAN, cpn_Bo = NAN;
    const double tBc = gemm_time_clk(wB, n, tB, cpn_B);   // B alone, with B clock sampled
    // B with k_occupy saturating A
    Shared* h = g.M.h;
    use(A);
    StreamOut* oA; CK(cudaMalloc((void**)&oA, sizeof(StreamOut)));
    StreamOut init{0ull, ~0ull, 0ull, 0u, 0u};
    CK(cudaMemcpyAsync(oA, &init, sizeof init, cudaMemcpyHostToDevice, A.s()));
    h->stop = 0; h->agg_started = 0;
    LAUNCH(A, k_occupy<<<g.gridA_occupy, kStreamThreads, 0, A.s()>>>(dA(&h->stop), oA, dA(&h->agg_t0), dA(&h->agg_started)));
    wait_flag(&h->agg_started, 10.0, "OCCUPY_A_STARTED");
    double tBo = gemm_time_clk(wB, n, tB, cpn_Bo);         // B with occupy in A, B clock sampled
    h->stop = 1;
    use(A); CU(cuStreamSynchronize(A.st));
    double tB2 = gemm_time_ms(wB, n);
    double expected = (double)g.P.dev_sms / (double)B.actual;
    double ratio = tB / tAll, occ = tBo / tBc, clk_occ = cpn_Bo / cpn_B;
    // 16b: G2 = G2a confinement only; the occupy-in-A effect is descriptive (power coupling), logged with B's
    // SM clock ratio with/without occupy. cuBLAS leakage onto A is judged by the per-process canary.
    bool p1 = std::fabs(ratio / expected - 1.0) <= 0.10;
    const char* ph[5] = {"B", "ALL", "B_clk", "B_occupyA", "B_again"};
    double tt[5] = {tB, tAll, tBc, tBo, tB2}, cc[5] = {NAN, NAN, cpn_B, cpn_Bo, NAN};
    for (int k = 0; k < 5; ++k) {
        Row r;
        r.i("block", k).s("phase", ph[k]).s("hp", "gemm8192").i("n_launch", n).d("hp_ms_median", tt[k]).d("sm_cyc_per_ns_B", cc[k]);
        emit(r);
    }
    char d[320];
    snprintf(d, sizeof d, "G2a ratio_B_over_ALL=%.4f expected=%.4f (dev_sms/B_sms; 1.43 at 132/92); descriptive: occupy_slowdown=%.4f "
             "B_clock_ratio_occupy_over_alone=%.4f B_again_ms=%.4f", ratio, expected, occ - 1.0, clk_occ, tB2);
    Row s;
    s.s("phase", "summary").s("hp", "gemm8192").d("clock_ratio_B", clk_occ).s("note", std::string("G2 ") + (p1 ? "PASS " : "FAIL ") + d);
    emit(s);
    FILE* f = fopen((g.out + "/gate.txt").c_str(), "w");
    if (f) { fprintf(f, "G2 %s G2a_confine=%s %s\n", p1 ? "PASS" : "FAIL", p1 ? "PASS" : "FAIL", d); fclose(f); }
    pairs_info(std::string("G2_GATE_") + (p1 ? "PASS" : "FAIL"), d);
    pairs_info("G2_OCCUPY_DESCRIPTIVE", d);
    meta("gate_G2", "{\"pass\":" + std::string(p1 ? "true" : "false") + ",\"rule\":\"G2a: B/ALL within 1.43 +-10% (16b)\",\"ratio\":" +
         jnum(ratio) + ",\"expected\":" + jnum(expected) + ",\"tB_ms\":" + jnum(tB) + ",\"tALL_ms\":" + jnum(tAll) +
         ",\"descriptive\":{\"tB_clk_ms\":" + jnum(tBc) + ",\"tB_occA_ms\":" + jnum(tBo) + ",\"occupy_slowdown\":" + jnum(occ - 1.0) +
         ",\"B_cyc_per_ns_alone\":" + jnum(cpn_B) + ",\"B_cyc_per_ns_occupy\":" + jnum(cpn_Bo) + ",\"B_clock_ratio\":" + jnum(clk_occ) + "}}");
}

// gate_primary (G2b): the only mode that launches on the primary context (LAUNCH would refuse it).
static void mode_gate_primary() {
    Part& A = g.P.A;
    setup_persist("off", 0, nullptr, 0);
    int nb = 4 * (int)g.P.dev_sms;
    u64 cycA = (u64)(g.cpn_start * (g.tiny ? 50e6 : 200e6));
    u64 cycP = (u64)(g.cpn_start * (g.tiny ? 5e6 : 20e6));
    use(A);
    unsigned* sA; u64 *a0, *a1;
    CK(cudaMalloc(&sA, nb * sizeof(unsigned))); CK(cudaMalloc(&a0, nb * sizeof(u64))); CK(cudaMalloc(&a1, nb * sizeof(u64)));
    LAUNCH(A, spin_log<<<nb, 128, 0, A.s()>>>(sA, a0, a1, cycA));
    CUcontext pc;
    CU(cuDevicePrimaryCtxRetain(&pc, g.P.dev));
    CU(cuCtxSetCurrent(pc));
    CUstream ps; CU(cuStreamCreate(&ps, CU_STREAM_NON_BLOCKING));
    unsigned* sP; u64 *p0, *p1;
    CK(cudaMalloc(&sP, nb * sizeof(unsigned))); CK(cudaMalloc(&p0, nb * sizeof(u64))); CK(cudaMalloc(&p1, nb * sizeof(u64)));
    spin_log<<<nb, 128, 0, (cudaStream_t)ps>>>(sP, p0, p1, cycP);    // primary-context launch (G2b by design)
    CK(cudaGetLastError());
    CU(cuStreamSynchronize(ps));
    std::vector<unsigned> smP(nb); std::vector<u64> tp0(nb), tp1(nb);
    CK(cudaMemcpy(smP.data(), sP, nb * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tp0.data(), p0, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tp1.data(), p1, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    CK(cudaFree(sP)); CK(cudaFree(p0)); CK(cudaFree(p1));
    CU(cuStreamDestroy(ps));
    use(A);
    CU(cuStreamSynchronize(A.st));
    CU(cuDevicePrimaryCtxRelease(g.P.dev));
    std::vector<unsigned> smA(nb); std::vector<u64> ta0(nb), ta1(nb);
    CK(cudaMemcpy(smA.data(), sA, nb * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ta0.data(), a0, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ta1.data(), a1, nb * sizeof(u64), cudaMemcpyDeviceToHost));
    u64 A0 = *std::min_element(ta0.begin(), ta0.end()), A1 = *std::max_element(ta1.begin(), ta1.end());
    std::set<unsigned> Aset(A.smids.begin(), A.smids.end());
    int onA = 0, onA_during = 0, A_off = 0, p_during = 0;
    for (int i = 0; i < nb; ++i) {
        bool during = tp0[i] < A1 && tp1[i] > A0;
        p_during += during;
        if (Aset.count(smP[i])) { ++onA; onA_during += during; }
        if (!Aset.count(smA[i])) ++A_off;
    }
    char d[256];
    snprintf(d, sizeof d, "primary_blocks=%d primary_during_A_spin=%d primary_on_A_smids=%d primary_on_A_during_A_spin=%d A_blocks_off_A_smids=%d",
             nb, p_during, onA, onA_during, A_off);
    Row r; r.i("block", 0).s("phase", "gate_primary").u("t_hp_start_ns", A0).u("t_hp_stop_ns", A1).s("note", d); emit(r);
    FILE* f = fopen((g.out + "/gate.txt").c_str(), "w");
    if (f) { fprintf(f, "G2b DESCRIPTIVE %s\n", d); fclose(f); }
    pairs_info("G2b_PRIMARY", d);
    meta("gate_G2b", "{\"primary_blocks\":" + jint(nb) + ",\"primary_during_A_spin\":" + jint(p_during) +
         ",\"primary_on_A_smids\":" + jint(onA) + ",\"primary_on_A_during_A_spin\":" + jint(onA_during) +
         ",\"A_blocks_off_A_smids\":" + jint(A_off) + "}");
}

// =============================================================================================
// startup correctness (every process, tiny sizes): copy output, chain checksum
// (every GEMM shape is CPU-checked on 64 outputs by gemm_setup, either --blas path)
// =============================================================================================
static void startup_checks() {
    Part& A = g.P.A;
    use(A);
    const size_t n16 = 65536;   // 1 MiB per array
    uint4* buf; CK(cudaMalloc((void**)&buf, 2 * n16 * 16));
    std::vector<uint32_t> hx(n16 * 4), hy(n16 * 4, 0);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (uint32_t)(i * 2654435761u + 12345u);
    CK(cudaMemcpyAsync(buf, hx.data(), n16 * 16, cudaMemcpyHostToDevice, A.s()));
    CK(cudaMemsetAsync(buf + n16, 0, n16 * 16, A.s()));
    LAUNCH(A, k_copy<<<g.gridA_copy, 256, 0, A.s()>>>(buf, buf + n16, n16, nullptr));
    CU(cuStreamSynchronize(A.st));
    CK(cudaMemcpy(hy.data(), buf + n16, n16 * 16, cudaMemcpyDeviceToHost));
    CK(cudaFree(buf));
    pairs_assert_fatal("STARTUP_COPY", hx == hy, "k_copy 1 MiB");

    PrivRng pr;
    const uint32_t n = 4096;
    ChaseArr c = chase_fill_private(n, true, pr, 99u);
        CK(cudaStreamSynchronize(0));   // chase_fill uploads on the legacy stream: finish before partition-stream use
    uint32_t *lat, *sink, *off, *rlat;
    CK(cudaMalloc((void**)&lat, n * 4)); CK(cudaMalloc((void**)&sink, 8));
    CK(cudaMalloc((void**)&off, kResLines * 4)); CK(cudaMalloc((void**)&rlat, kResLines * 4));
    std::vector<uint32_t> ho(kResLines);
    uint32_t want = 0;
    for (uint32_t i = 0; i < kResLines; ++i) { ho[i] = (i % (n / 32)) * 32u; want ^= c.h_chain[ho[i]]; }
    CK(cudaMemcpyAsync(off, ho.data(), kResLines * 4, cudaMemcpyHostToDevice, A.s()));
    LAUNCH(A, k_concurrent_hops_dep<<<1, 32, 0, A.s()>>>(c.d, n, n, lat, sink, dA(&g.M.h->go)));
    LAUNCH(A, k_residency_dep<<<1, 32, 0, A.s()>>>(c.d, off, kResLines, rlat, sink + 1));
    CU(cuStreamSynchronize(A.st));
    uint32_t hs[2]; CK(cudaMemcpy(hs, sink, 8, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> hl(n); CK(cudaMemcpy(hl.data(), lat, n * 4, cudaMemcpyDeviceToHost));
    bool lat_ok = std::all_of(hl.begin(), hl.end(), [](uint32_t x) { return x > 0; });
    CK(cudaFree(lat)); CK(cudaFree(sink)); CK(cudaFree(off)); CK(cudaFree(rlat)); CK(cudaFree(c.d));
    pairs_assert_fatal("STARTUP_CHAIN", hs[0] == 0u && lat_ok, "4096-hop walk returns to 0: end=" + std::to_string(hs[0]));
    pairs_assert_fatal("STARTUP_RESIDENCY_CHECKSUM", hs[1] == want, "xor=" + std::to_string(hs[1]) + " want=" + std::to_string(want));
}

// =============================================================================================
// main
// =============================================================================================
static void mkdir_p_new(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0) usage("--out " + path + " exists (refusing)");
    for (size_t p = path.find('/', 1); p != std::string::npos; p = path.find('/', p + 1)) {
        std::string pre = path.substr(0, p);
        if (mkdir(pre.c_str(), 0755) != 0 && errno != EEXIST) usage("cannot create " + pre);
    }
    if (mkdir(path.c_str(), 0755) != 0) usage("cannot create --out " + path);
}

// --log-smid (opt-in): smid_A/B (measure_smids / spin_log lists), per-SM median latency of one dependent L2 load
// (k_smid_lat, 32 reps), near/far split at the midpoint of the two latency modes (2-means). Descriptive only.
static void log_smid() {
    const uint32_t reps = 32; const int smem = 160 * 1024;   // > half an SM's shared memory: at most 1 block per SM
    CK(cudaFuncSetAttribute(k_smid_lat, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    std::vector<std::vector<unsigned>> ids(2); std::vector<std::vector<double>> med(2); int k = 0;
    uint32_t *line = nullptr, *sink = nullptr; use(g.P.A);
    CK(cudaMalloc((void**)&line, 128)); CK(cudaMemset(line, 0, 128)); CK(cudaMalloc((void**)&sink, 4)); CK(cudaDeviceSynchronize());
    for (Part* p : {&g.P.A, &g.P.B}) {
        const unsigned nb = p->actual; uint32_t *sm_d = nullptr, *lat_d = nullptr; use(*p);
        CK(cudaMalloc((void**)&sm_d, nb * 4)); CK(cudaMalloc((void**)&lat_d, (size_t)nb * reps * 4));
        LAUNCH((*p), k_smid_lat<<<nb, 32, smem, p->s()>>>(line, 0u, reps, sm_d, lat_d, sink));
        CU(cuStreamSynchronize(p->st));
        std::vector<uint32_t> sm(nb), lat((size_t)nb * reps);
        CK(cudaMemcpy(sm.data(), sm_d, nb * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(lat.data(), lat_d, lat.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(sm_d)); CK(cudaFree(lat_d));
        std::vector<std::pair<unsigned, double>> v;
        for (unsigned b = 0; b < nb; ++b) {
            std::vector<uint32_t> x(lat.begin() + (size_t)b * reps, lat.begin() + (size_t)(b + 1) * reps); std::sort(x.begin(), x.end());
            v.push_back({sm[b], (x[reps / 2 - 1] + x[reps / 2]) / 2.0});
        }
        std::sort(v.begin(), v.end());
        for (auto& e : v) { ids[k].push_back(e.first); med[k].push_back(e.second); }
        ++k;
    }
    CK(cudaFree(line)); CK(cudaFree(sink));
    std::vector<double> all(med[0]); all.insert(all.end(), med[1].begin(), med[1].end());
    double lo = *std::min_element(all.begin(), all.end()), hi = *std::max_element(all.begin(), all.end());
    for (int it = 0; it < 50 && hi > lo; ++it) {   // 2-means: the two latency modes
        double cut = (lo + hi) / 2, sl = 0, sh = 0; int nl = 0, nh = 0;
        for (double x : all) { if (x < cut) { sl += x; ++nl; } else { sh += x; ++nh; } }
        if (!nl || !nh) break;
        lo = sl / nl; hi = sh / nh;
    }
    const double cut = (lo + hi) / 2;
    auto jd = [](const std::vector<double>& v) { std::string s = "["; for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + jnum(v[i]); return s + "]"; };
    auto nn = [&](int i) { long n = 0; for (double x : med[i]) n += x < cut; return n; };
    meta("log_smid", "{\"smid_A\":" + jarr(g.P.A.smids) + ",\"smid_B\":" + jarr(g.P.B.smids) +
                     ",\"lat_smid_A\":" + jarr(ids[0]) + ",\"lat_smid_B\":" + jarr(ids[1]) +
                     ",\"smid_lat_A\":" + jd(med[0]) + ",\"smid_lat_B\":" + jd(med[1]) + ",\"reps\":" + jint(reps) +
                     ",\"mode_near\":" + jnum(lo) + ",\"mode_far\":" + jnum(hi) + ",\"split_cyc\":" + jnum(cut) +
                     ",\"n_near_A\":" + jint(nn(0)) + ",\"n_far_A\":" + jint((long)med[0].size() - nn(0)) +
                     ",\"n_near_B\":" + jint(nn(1)) + ",\"n_far_B\":" + jint((long)med[1].size() - nn(1)) +
                     ",\"note\":\"descriptive only; median of 32 timed ld.global.cg of one fixed line per SM\"}");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--selftest") return selftest();   // 14j rule, no GPU
    if (argc == 2 && std::string(argv[1]) == "--twin-bif-list") {   // no GPU: the instances this binary logs as bif_formula=upper_bound,
        for (int v : {4, 8, 16}) for (int u : {1, 2, 4, 8, 16}) for (int m : {0, 1})   // compared against twin_sass_gate.sh ORDER lines
            if (twin_fn(v, u, m) && twin_bif_upper_bound(v, u, m)) printf("%d.%d.%d\n", v, u, m);
        return 0;
    }
    static const std::set<std::string> known = {"mode", "out", "binhash", "reps", "split-a", "hp", "be", "duty",
                                                "persist", "P", "pair", "cell", "blas", "be-window",
                                                "stop-mem", "chase-atomics", "chase-grid", "twin-sizes", "twin-throttle", "chase-pollers", "chase-backoff-ns", "pre-evict", "be-ctx",
                                                "hp-rotate-b", "persist-buf", "persist-mib", "be-ctas", "mem-check", "lt-algo", "lt-count", "fma-iters", "stream-unroll", "hp-ctas", "log-smid", "clk-spin-a", "clk-burst", "nan-check", "plant", "cold-start", "tw-vec", "tw-unroll", "tw-ctas-sm", "tw-threads", "tw-grid"};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        g.argline += (i > 1 ? " " : "") + a;
        if (a == "--tiny") { g.tiny = true; continue; }
        if (a.compare(0, 2, "--") != 0 || i + 1 >= argc) usage("bad argument " + a);
        std::string k = a.substr(2);
        if (!known.count(k)) usage("unknown argument " + a);
        g.kv[k] = argv[++i];
        g.argline += " " + g.kv[k];
    }
    g.mode = arg("mode");
    static const std::set<std::string> modes = {"gate_cublas", "gate_isolation", "gate_primary", "footprint_sweep", "sens",
                                                "matched", "real", "sampler", "persist", "onset", "pilot", "t0"};
    if (!modes.count(g.mode)) usage("--mode must be one of gate_cublas gate_isolation gate_primary footprint_sweep sens matched real sampler persist onset pilot t0");
    g.out = arg("out");
    if (g.out.empty()) usage("--out required");
    if (arg("binhash").empty()) usage("--binhash required");
    g.reps = has("reps") ? std::stoi(arg("reps")) : (g.tiny ? 2 : 0);
    g.split_a = std::stoi(arg("split-a", "40"));
    if (g.tiny) g.split_a = 8;
    if (g.split_a <= 0 || g.split_a % 8) usage("--split-a must be a positive multiple of 8");
    const std::string hpn = arg("hp"), ben = arg("be", "none"), duty = arg("duty", "100"), pers = arg("persist", "off");
    if (duty != "25" && duty != "50" && duty != "100") usage("--duty must be 25, 50 or 100");
    if (pers != "off" && pers != "real" && pers != "placebo") usage("--persist must be off, real or placebo");
    const std::string blas = arg("blas", "gemmex"), bew = arg("be-window", "off");
    if (blas != "gemmex" && blas != "lt") usage("--blas must be gemmex or lt");
    g_lt = blas == "lt";
    if (has("lt-algo")) {
        g_lt_algo = std::stoi(arg("lt-algo"));
        g_lt_count = std::stoi(arg("lt-count", "8"));
        if (g_lt_count < 1 || g_lt_count > 32) usage("--lt-count K: 1 <= K <= 32");
        if (g_lt_algo < 0 || g_lt_algo >= g_lt_count) usage("--lt-algo N: 0 <= N < --lt-count (default 8)");
        meta("lt_algo", jint(g_lt_algo)); meta("lt_count", jint(g_lt_count));
    } else if (has("lt-count")) usage("--lt-count needs --lt-algo");
    if (has("fma-iters")) {
        g_fma_iters = (uint32_t)std::stoul(arg("fma-iters"));
        if (g_fma_iters < 1) usage("--fma-iters N >= 1");
        meta("fma_iters", jint(g_fma_iters));
    }
    if (bew != "off" && bew != "streaming") usage("--be-window must be off or streaming");
    if (bew != "off" && g.mode != "real" && g.mode != "matched" && g.mode != "pilot") usage("--be-window applies to modes real, matched, pilot");
    if (g.mode == "gate_isolation" && (has("hp") || has("be") || pers != "off")) usage("gate_isolation takes no --hp/--be/--persist (copy16 vs occupy)");
    GemmShape dummy_sh;
    auto in = [](const std::string& x, std::initializer_list<const char*> l) {
        for (const char* s : l) if (x == s) return true;
        return false;
    };
    if (arg("stop-mem", "host") != "host" && arg("stop-mem") != "device") usage("--stop-mem must be host or device");
    if (arg("clk-spin-a", "0") != "0" && arg("clk-spin-a") != "1") usage("--clk-spin-a must be 0 or 1");
    if (has("clk-burst")) {
        const std::string v = arg("clk-burst");
        if (v.empty() || v.size() > 4 || v.find_first_not_of("0123456789") != std::string::npos || std::stoi(v) < 20 || std::stoi(v) > kMaxBurst)
            usage("--clk-burst must be an integer reps count in [20, 4000]");
    }
    if (arg("nan-check", "0") != "0" && arg("nan-check") != "1") usage("--nan-check must be 0 or 1");
    if (has("plant") && !in(arg("plant"), {"uuid", "nan_before", "nan_after", "spin_smid", "spin_starve", "mapped_reads", "refill"}))
        usage("--plant uuid|nan_before|nan_after|spin_smid|spin_starve|mapped_reads|refill (smoke only; the run must FAIL)");
    if (has("plant") && arg("cell").rfind("SMOKE_", 0) != 0) usage("--plant only in SMOKE_ cells");
    if (has("cold-start") && !(std::stod(arg("cold-start")) >= 1.0 && std::stod(arg("cold-start")) <= 60.0)) usage("--cold-start S: 1..60 s idle");
    if (arg("chase-atomics", "hot") != "hot" && arg("chase-atomics") != "off") usage("--chase-atomics must be hot or off");
    if (has("chase-grid") && arg("chase-grid") != "b") usage("--chase-grid takes only b");
    if (has("twin-throttle") && arg("twin-throttle") != "0") usage("--twin-throttle takes only 0");
    if (has("twin-sizes") != has("twin-throttle")) usage("--twin-sizes and --twin-throttle 0 go together");
    if (has("twin-sizes") && has("pair")) usage("--twin-sizes replaces --pair");
    if (has("chase-pollers") && (std::stoul(arg("chase-pollers")) < 1 || arg("chase-atomics", "hot") != "off"))
        usage("--chase-pollers N (N >= 1) needs --chase-atomics off (hot = every thread polls every round)");
    if (has("chase-backoff-ns") && (!has("chase-pollers") || std::stoul(arg("chase-backoff-ns")) > 1000000))
        usage("--chase-backoff-ns NS (<= 1e6) needs --chase-pollers");
    if (g.mode == "sens" && (!in(hpn, {"copy4", "copy8", "copy12", "copy16", "gemm512", "fma"}) || (pers != "off" && !in(hpn, {"copy4", "copy8"}))))
        usage("sens: --hp copy4|copy8|copy12|copy16|gemm512|fma; persist only for copy4|copy8 (SST T6)");
    if (g.mode == "matched" && (!in(hpn, {"copy8", "copy12", "copy16"}) || !in(ben, {"small", "large"})))
        usage("matched: --hp copy8|copy12|copy16 --be small|large --pair pair.json");
    double Sx = 0;
    const bool be_ok = ben == "none" || (is_twin(ben) && g.mode == "pilot") || (is_be_gemm(ben) && gemm_named(ben, dummy_sh)) || parse_suffix(ben, "stream", Sx) ||
                       (ben == "copy64" && g.mode == "pilot") || (ben == "fma" && g.mode == "pilot") || (ben == "gemm8192" && g.mode == "pilot");   // MECH: copy be in pilot only; T1: fma be
    if ((has("tw-vec") || has("tw-unroll") || has("tw-ctas-sm") || has("tw-threads") || has("tw-grid")) && !is_twin(ben)) usage("--tw-* apply to --be twin_gemv|twin_stream");
    if (is_twin(ben)) {   // MECH Step 2: D1's shape (gateup1), pilot only
        GemmShape s1; gemm_named("gateup1", s1);
        const std::string e = twin_param_error(twin_args(ben), s1.K);
        if (!e.empty()) usage("twin: " + e);
    }
    if (g.mode == "pilot" && !(be_ok && ((in(hpn, {"gemm512", "prefill_gateup", "down1", "gateup1"}) && pers == "off") ||
                                         (in(hpn, {"copy16", "copy64", "fma"}) && arg("hp-rotate-b", "4") == "1" && !has("persist-buf")))))
        usage("pilot: --hp gemm512 --be none|cuBLAS shape [--hp-rotate-b K] [--persist-buf], or lever positive control "
              "--hp copy16 --be stream48 --hp-rotate-b 1 [--persist real|placebo --P MiB]");
    if (g.mode == "t0" && (has("hp") || !(is_be_gemm(ben) && gemm_named(ben, dummy_sh)) || pers != "off"))
        usage("t0: --be cuBLAS shape [--be-ctx b|all], no --hp");
    if (has("persist-buf") && !in(arg("persist-buf"), {"A", "placebo", "none"})) usage("--persist-buf must be A, placebo or none");
    if ((has("persist-buf") || has("persist-mib")) && g.mode != "pilot") usage("--persist-buf/--persist-mib apply to mode pilot");
    if (has("hp-rotate-b") && g.mode != "pilot") usage("--hp-rotate-b applies to mode pilot");
    if (has("hp-ctas") && arg("hp", "").rfind("copy", 0) != 0) usage("--hp-ctas applies to a copy hp");
    if (g.mode == "real" && (!in(hpn, {"copy8", "copy12", "copy16", "gemm512", "fma"}) ||
                             !(is_be_gemm(ben) && gemm_named(ben, dummy_sh)) || pers == "placebo"))
        usage("real: --hp copy8|copy12|copy16|gemm512 --be gateupM|downM (M 1,4,8,16,64,256)|gemm4096|prefill_gateup --persist off|real");
    if (g.mode == "onset" && !in(ben, {"stream48", "chase100", "gateup1", "down1", "gemm4096", "prefill_gateup"}))
        usage("onset: --be stream48|chase100|gateup1|down1|gemm4096|prefill_gateup");
    if (g.mode == "persist" && (!in(arg("P", ""), {"0", "10", "24"}) || (has("be") && ben != "chase100")))
        usage("persist: --P 0|10|24 (be is chase100)");
    if ((g.mode == "sampler" || g.mode == "persist" || g.mode == "onset") && has("hp")) usage("--hp is not used in " + g.mode);

    if (has("cell")) g.cell = arg("cell");
    else {
        g.cell = g.mode;
        for (const char* k : {"hp", "be", "duty", "persist", "P", "split-a"})
            if (has(k)) g.cell += std::string("|") + k + "=" + arg(k);
        if (g.tiny) g.cell += "|tiny";
    }
    mkdir_p_new(g.out);
    perr::asserts_path() = g.out + "/asserts.txt";
    { FILE* f = fopen(perr::asserts_path().c_str(), "w"); if (f) fclose(f); }
    perr::exit_hook() = exit_hook_fn;
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
    g.res = fopen((g.out + "/results.csv").c_str(), "w");
    if (!g.res) usage("cannot write results.csv");
    for (size_t c = 0; c < kCols.size(); ++c) fprintf(g.res, "%s%s", c ? "," : "", kCols[c].c_str());
    fprintf(g.res, "\n");

    meta("args", jstr(g.argline));
    meta("cell", jstr(g.cell));
    meta("mode", jstr(g.mode));
    {   // planted-fault provenance (29 Nov): every process, every mode, with the other top-level fields (before any device work,
        // so error/signal exits record it too). run_gated.pbs requires set=false in every batch process (d1_busy.py --stall-check).
        const char* st = getenv("PAIRS_D1_STALL_US");
        meta("d1_stall", st ? std::string("{\"set\":true,\"us\":") + jint((long long)atol(st)) + "}" : std::string("{\"set\":false}"));
    }
    meta("binhash", jstr(arg("binhash")));
    meta("prereg", "{\"binding\":" + jstr(kPreregBinding) + ",\"amendment4c\":" + jstr(kPreregAmend4c) + ",\"amendment4b_16a\":" + jstr(kPreregAmend4b16a) + ",\"amendment4b_consolidated\":" + jstr(kPreregAmend4bc) + ",\"amendment4b\":" + jstr(kPreregAmend4b) + ",\"amendment4\":" + jstr(kPreregAmend4) + ",\"amendment3_14i\":" + jstr(kPreregAmend3b) + ",\"amendment3\":" + jstr(kPreregAmend3) + ",\"amendment2\":" + jstr(kPreregAmend2) + ",\"amendment1\":" + jstr(kPreregAmend1) + ",\"card\":" + jstr(kPreregCard) + "}");
    meta("blas", "{\"path\":" + jstr(g_lt ? "cublasLt" : "cublasGemmEx") + ",\"flag\":" + jstr(arg("blas", "gemmex")) +
         ",\"gemmex_call\":\"cublasGemmEx(T,N,N,M,K,W[N,K],x,out) bf16 CUBLAS_COMPUTE_32F CUBLAS_GEMM_DEFAULT\",\"workspace_bytes\":" +
         jint((long long)kLtWorkspace) + "}");
    meta("tiny", g.tiny ? "true" : "false");
    const char* cvd = getenv("CUDA_VISIBLE_DEVICES");
    const char* ocvd = getenv("PAIRS_ORIG_CVD");
    meta("CUDA_VISIBLE_DEVICES", cvd ? jstr(cvd) : "null");
    meta("gpu_uuid", cvd && std::string(cvd).rfind("GPU-", 0) == 0 ? jstr(cvd) : "null");   // run_pairs.sh pins the picked GPU by UUID
    meta("CUDA_VISIBLE_DEVICES_original", ocvd ? jstr(ocvd) : (cvd ? jstr(cvd) : "null"));
    char host[256] = {0}; gethostname(host, sizeof host - 1);
    meta("host", jstr(host));
    meta("start_wall_ns", jint((long long)now_ns()));

    // ---- device, partitions ----
    CU(cuInit(0));
    CUdevice dev; CU(cuDeviceGet(&dev, 0));
    char name[256] = {0}; CU(cuDeviceGetName(name, sizeof name - 1, dev));
    CUuuid uu; CU(cuDeviceGetUuid(&uu, dev));
    char us[64];
    const unsigned char* b = (const unsigned char*)uu.bytes;
    snprintf(us, sizeof us, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    int drv = 0, rt = 0; CU(cuDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt));
    meta("device", "{\"name\":" + jstr(name) + ",\"uuid\":" + jstr(us) + "}");
    {   // T1-T4 trust: the opened device must be the GPU the runner pinned (fatal on mismatch)
        bool pinned = false; std::string why;
        const char* pin = plant_is("uuid") ? "GPU-00000000-dead-beef-0000-000000000000" : cvd;   // smoke: wrong pin
        const bool ok = uuid_check(us, pin, pinned, why);
        if (pinned) pairs_assert_fatal("UUID_SELFCHECK", ok, why); else pairs_info("UUID_SELFCHECK", why);
    }
    meta("versions", "{\"nvcc\":\"" + std::to_string(__CUDACC_VER_MAJOR__) + "." + std::to_string(__CUDACC_VER_MINOR__) + "." +
         std::to_string(__CUDACC_VER_BUILD__) + "\",\"runtime\":" + jint(rt) + ",\"driver\":" + jint(drv) +
         ",\"cublasLt\":" + jint((long long)cublasLtGetVersion()) + "}");
    int clk = 0, mclk = 0, l2 = 0, pmax = 0, wmax = 0;
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
    CK(cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    CK(cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, 0));
    CK(cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, 0));
    g.persist_max = (size_t)pmax; g.window_max = (size_t)wmax; g.l2_bytes = (size_t)l2;
    meta("clocks_attr", "{\"sm_clock_khz\":" + jint(clk) + ",\"mem_clock_khz\":" + jint(mclk) + "}");
    meta("l2CacheSize", jint(l2));
    meta("persistingL2CacheMaxSize", jint(pmax));
    meta("accessPolicyMaxWindowSize", jint(wmax));

    make_partitions(g.P, dev, (unsigned)g.split_a, g.mode == "gate_cublas" || arg("be-ctx", "b") == "all");
    persist_reset_all("start");
    for (Part* p : parts()) measure_smids(*p, g.P.dev_sms, 1000000ull);
    pairs_assert("SPLIT_A", g.P.A.actual == (unsigned)g.split_a,
                 "requested " + std::to_string(g.split_a) + " granted " + std::to_string(g.P.A.actual));
    pairs_assert_fatal("SPLIT_B", g.P.B.actual == g.P.dev_sms - (unsigned)g.split_a,
                       "B granted " + std::to_string(g.P.B.actual) + ", expected dev_sms - split_a = " +
                       std::to_string(g.P.dev_sms - (unsigned)g.split_a));
    if (arg("log-smid", "0") == "1") log_smid();   // MECH/RW (opt-in): SM placement + per-SM L2 line latency, before warm-up
    {
        std::set<unsigned> sa(g.P.A.smids.begin(), g.P.A.smids.end());
        int both = 0; for (unsigned s : g.P.B.smids) both += sa.count(s);
        pairs_assert("SMIDS_DISJOINT", both == 0, "A=" + std::to_string(g.P.A.smids.size()) + " B=" +
                     std::to_string(g.P.B.smids.size()) + " shared=" + std::to_string(both));
    }
    std::string pm = "{\"dev_sms\":" + jint(g.P.dev_sms) + ",\"split_a\":" + jint(g.split_a);
    for (Part* p : parts())
        pm += ",\"" + p->name + "\":{\"sm_req\":" + jint(p->req) + ",\"sm_actual\":" + jint(p->actual) + ",\"smids\":" + jarr(p->smids) + "}";
    meta("partitions", pm + "}");
    g.M.alloc(g.P.A);
    for (Part* p : parts()) g.M.map_into(*p);
    CU(cuGreenCtxStreamCreate(&g.B2, g.P.B.g, CU_STREAM_NON_BLOCKING, 0));
    CU(cuGreenCtxStreamCreate(&g.A2, g.P.A.g, CU_STREAM_NON_BLOCKING, 0));   // T1 clock spin stream
    {
        use(g.P.A);
        int nbs = 0, nbc = 0, nbo = 0, tpsm = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbs, k_stream, kStreamThreads, 0));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbo, k_occupy, kStreamThreads, 0));
        CK(cudaDeviceGetAttribute(&tpsm, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
        g.gridA_occupy = (unsigned)nbo * g.P.A.actual;
        g.gridB_occupy = (unsigned)nbo * g.P.B.actual;
        pairs_info("OCCUPY_GRID", "k_occupy blocks_per_sm=" + std::to_string(nbo) + " threads_per_sm=" +
                   std::to_string(nbo * kStreamThreads) + " of max " + std::to_string(tpsm));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbc, k_copy, 256, 0));
        g.gridA_stream = (unsigned)nbs * g.P.A.actual;
        g.gridB_stream = (unsigned)nbs * g.P.B.actual;
        g.gridA_copy = (unsigned)nbc * g.P.A.actual;
        g.gridA_warm = 4 * g.P.A.actual;
        meta("occupy_grid", "{\"blocks_per_sm\":" + jint(nbo) + ",\"threads_per_sm\":" + jint(nbo * kStreamThreads) +
             ",\"max_threads_per_sm\":" + jint(tpsm) + ",\"gridA\":" + jint(g.gridA_occupy) + ",\"gridB\":" + jint(g.gridB_occupy) + "}");
        meta("grids", "{\"k_stream_blocks_per_sm\":" + jint(nbs) + ",\"gridA_stream\":" + jint(g.gridA_stream) +
             ",\"gridB_stream\":" + jint(g.gridB_stream) + ",\"gridA_copy\":" + jint(g.gridA_copy) +
             ",\"gridA_warm\":" + jint(g.gridA_warm) + ",\"threads\":" + jint(kStreamThreads) + "}");
    }
    g.cpn_start = clock_probe("start");
    wall_offset("start");
    startup_checks();
    write_meta();

    g_base.s("cell", g.cell).s("mode", g.mode).s("hp", hpn).s("be", ben).s("duty_pct", duty).i("split_a", g.split_a).s("persist", "off");
    if (g.mode == "sampler" || g.mode == "persist" || g.mode == "onset") g_base.s("hp", "sampler");
    if (g.mode == "persist") g_base.s("be", "chase100");

    check_signal();
    if (g.mode == "gate_cublas") mode_gate_cublas();
    else if (g.mode == "gate_isolation") mode_gate_isolation();
    else if (g.mode == "gate_primary") mode_gate_primary();
    else if (g.mode == "footprint_sweep") mode_footprint_sweep();
    else if (g.mode == "sens" || g.mode == "matched" || g.mode == "real" || g.mode == "pilot") mode_ab();
    else if (g.mode == "t0") mode_t0();
    else if (g.mode == "sampler") mode_sampler_like(ben, false);
    else if (g.mode == "persist") mode_sampler_like("chase100", false);
    else if (g.mode == "onset") mode_sampler_like(ben, true);

    // ---- finish ----
    g.cpn_end = clock_probe("end");
    double drift = std::fabs(g.cpn_end / g.cpn_start - 1.0);
    char d[128]; snprintf(d, sizeof d, "cyc_per_ns start=%.6f end=%.6f drift=%.5f", g.cpn_start, g.cpn_end, drift);
    // 16d: drift is descriptive (power-driven clock changes); only > 10% (a broken timer) is a FAIL
    pairs_info("CLOCK_DRIFT", d);
    pairs_assert("G7_CLOCK_DRIFT", drift < 0.10, std::string(d) + " (exclusion only above 10%, amendment 4b 16d)");
    meta("clock_drift", jnum(drift));
    wall_offset("end");
    if (!g_gemm_meta.empty() && !g_lt) pairs_info("G3_ALGO_FIXED", "gemmex path: CUBLAS_GEMM_DEFAULT, algorithm chosen inside cuBLAS (not observable)");
    for (auto& kv : lt_plans()) {   // G3 (--blas lt): fresh heuristic query now vs the algo logged at the start
        Part* pp = g_plan_part.count(kv.first) ? g_plan_part[kv.first] : &g.P.B;
        int id = -1; unsigned tile = 0, stages = 0;
        lt_requery(lt_for(*pp), kv.second, id, tile, stages);
        char d3[200];
        snprintf(d3, sizeof d3, "%s start algo_id=%d tile=%u stages=%u; end requery algo_id=%d tile=%u stages=%u",
                 kv.first.c_str(), kv.second.algo_id, kv.second.tile, kv.second.stages, id, tile, stages);
        pairs_assert("G3_ALGO_FIXED", id == kv.second.algo_id && tile == kv.second.tile && stages == kv.second.stages, d3);
    }
    persist_reset_all("exit");
    if (g.samples) fclose(g.samples);
    fclose(g.res);
    int code = perr::n_fail().load() > 0 ? 3 : 0;
    meta("exit_path", jstr("normal"));
    meta("exit_code", jint(code));
    meta("end_wall_ns", jint((long long)now_ns()));
    write_meta();
    perr::exiting() = true;
    fflush(stdout);
    std::_Exit(code);
}
