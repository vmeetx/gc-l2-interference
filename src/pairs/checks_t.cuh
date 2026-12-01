// checks_t.cuh: T1-T4 build (2026-11-28). Device kernels for the third clock observer and the NaN check,
// plus host-pure verdict functions that --selftest exercises with planted failures (no GPU needed).
#pragma once
#include <string>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

// ---------------------------------------------------------------------------------------------
// T1 third clock observer. API choice (rejections kept here, BUILD_SPEC_T.md 2):
//  - nvidia-smi at 100 ms: rejected, it is the contested observer itself (flat 1980 MHz in RW).
//  - k_spin AFTER the hp block (pairs.cu hp_block): rejected for T1, it reads the clock after P1, not during it.
//  - k_spin_until on B (16c): rejected, wrong partition (B, not P1's A).
//  - CUPTI PM sampling / Nsight: rejected, needs profiler rights and perturbs the co-run it measures.
//  - Survivor: one thread on A's second stream, running DURING the hp block, logging clock64 cycles and
//    globaltimer ns per 1 ms window. Confirmed by: the spin on/off negative control (P1 solo time equal within
//    noise) and the FMA positive control (a power-heavy neighbour must lower cycles/ns).
// out layout: [0]=gt0 [1]=windows written (may exceed cap) [2]=guard hit [3]=%smid of the spin;
// [4]=min nonzero delta between consecutive %globaltimer reads (ns; ~0ull if never advanced): CLK_GT_TICK_NS;
// window w at kSpinHdr+3w: {gt_end, cyc, ns}. The smid is checked against partition A's SM list (fatal if not).
constexpr unsigned kSpinLogCap = 4096;
constexpr unsigned kSpinHdr = 5;
constexpr int kSpinMinWin = 15;   // T1 amendment 2026-11-29: CLK_SPIN_A_VALID needs >= 15 windows in the burst span
__global__ void k_spin_log(const volatile uint32_t* flag, unsigned long long guard_ns, unsigned long long win_ns,
                           unsigned long long* out, unsigned cap) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long g0, gw, g1, gp, hit = 0, tick = ~0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    gw = g0; gp = g0;
    long long cw = clock64(), c1;
    unsigned n = 0;
    for (;;) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        c1 = clock64();
        if (g1 != gp) { if (g1 - gp < tick) tick = g1 - gp; gp = g1; }
        if (g1 - gw >= win_ns) {
            if (n < cap) { out[kSpinHdr + 3 * n] = g1; out[kSpinHdr + 1 + 3 * n] = (unsigned long long)(c1 - cw); out[kSpinHdr + 2 + 3 * n] = g1 - gw; }
            ++n; gw = g1; cw = c1;
            if (*flag != 0u) break;
        }
        if (g1 - g0 >= guard_ns) { hit = 1; break; }
    }
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    out[0] = g0; out[1] = n; out[2] = hit; out[3] = sm; out[4] = tick;
}

// T1 positive control: k_occupy's protocol plus dense FMA (two dependent chains per thread, 256 FMAs per poll),
// no memory traffic. A power-heavy neighbour that must lower partition A's SM clock, else T1 is VOID.
__global__ void __launch_bounds__(kStreamThreads)
k_fma_be(const volatile uint32_t* stop, StreamOut* out, volatile u64* start_slot, volatile uint32_t* started, float* sink) {
    __shared__ volatile uint32_t s_stop;
    if (threadIdx.x == 0) s_stop = 0u;
    be_start(nullptr, stop, out, start_slot, started);
    u64 last = 0, last_m = 0;
    float a = threadIdx.x * 1e-3f, d = 0.5f;
    const float m = 1.0001f, c = 0.9999f;
    for (;;) {
#pragma unroll 64
        for (int k = 0; k < 256; ++k) { a = fmaf(a, m, c); d = fmaf(d, c, m); }
        if (threadIdx.x == 0 && poll_stop(stop, out, gtimer(), last, last_m)) s_stop = 1u;
        if (s_stop) break;
    }
    if ((threadIdx.x & 31u) == 0) atomicMax(&out->t1, gtimer());
    if (a + d == 12345.0f) sink[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = a;   // keeps the chains live
}

// NaN check (C13). bf16 quiet NaN = 0x7FC0. Fill every output element, count non-finite after the GEMM.
// A GEMM that skips tiles leaves NaN; a wrong-partition or spoofed SM count that drops work shows here.
__global__ void k_fill_nan_bf16(uint16_t* d, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = 0x7FC0u;
}
__global__ void k_count_nonfinite_bf16(const uint16_t* d, size_t n, unsigned long long* cnt) {
    unsigned long long c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        c += ((d[i] & 0x7F80u) == 0x7F80u);   // exponent all ones: Inf or NaN
    if (c) atomicAdd(cnt, c);
}

// ---------------------------------------------------------------------------------------------
// Host-pure verdicts. Each has a planted failure in selftest_t() that MUST return false.

// UUID self-check: the device the process opened must be the GPU the runner pinned (first CVD entry, which
// may be a UUID prefix). No pin (CVD unset or an index) -> pinned=false, verdict true, logged as NOPIN.
inline bool uuid_check(const std::string& dev_uuid, const char* cvd, bool& pinned, std::string& why) {
    pinned = false;
    if (!cvd || std::strncmp(cvd, "GPU-", 4) != 0) { why = "NOPIN"; return true; }
    std::string first(cvd);
    const size_t comma = first.find(',');
    if (comma != std::string::npos) first = first.substr(0, comma);
    pinned = true;
    const bool ok = first.size() >= 8 && dev_uuid.compare(0, first.size(), first) == 0;
    why = "device=" + dev_uuid + " pinned=" + first;
    return ok;
}

// NaN verdict: zero non-finite outputs and the count really ran (cnt_ran guards a count kernel that never wrote).
inline bool nan_check(unsigned long long nonfinite, bool cnt_ran) { return cnt_ran && nonfinite == 0ull; }

// T1 observer verdict for one block: windows wholly inside the hp span [t0, t1]; valid iff >= kSpinMinWin such windows,
// no guard hit, and they cover >= 25% of the span (a spin starved until P1 ended covers ~0 and is rejected).
struct SpinA { int n_in = 0; double cpn_med = NAN, cpn_min = NAN, cover = 0; bool guard = false, valid = false; };
inline SpinA spin_a_reduce(const unsigned long long* out, unsigned cap, unsigned long long t0, unsigned long long t1) {
    SpinA s;
    s.guard = out[2] != 0;
    const unsigned n = (unsigned)std::min<unsigned long long>(out[1], cap);
    std::vector<double> c;
    double in_ns = 0;
    for (unsigned w = 0; w < n; ++w) {
        const unsigned long long ge = out[kSpinHdr + 3 * w], cy = out[kSpinHdr + 1 + 3 * w], ns = out[kSpinHdr + 2 + 3 * w];
        if (ns == 0 || ge < ns || ge - ns < t0 || ge > t1) continue;
        c.push_back((double)cy / (double)ns);
        in_ns += (double)ns;
    }
    s.n_in = (int)c.size();
    if (!c.empty()) {
        std::sort(c.begin(), c.end());
        s.cpn_med = c[c.size() / 2]; s.cpn_min = c.front();
    }
    s.cover = t1 > t0 ? in_ns / (double)(t1 - t0) : 0;
    s.valid = s.n_in >= kSpinMinWin && !s.guard && s.cover >= 0.25;
    return s;
}

// --stop-mem device scope: every device-polling neighbour (stream incl. copy/unroll, occupy, chase). The cuBLAS
// neighbour is host-launched and never polls the flag: not applicable, and the flag stays host for it.
enum StopScopeKind { SSK_NONE, SSK_STREAM, SSK_OCCUPY, SSK_CHASE, SSK_GEMM };
inline bool stop_dev_applies(StopScopeKind k) { return k == SSK_STREAM || k == SSK_OCCUPY || k == SSK_CHASE; }

inline bool smid_in(unsigned sm, const std::vector<unsigned>& set) {
    for (unsigned x : set) if (x == sm) return true;
    return false;
}
// T2 mapped-flag reads: device-flag run must read the host-mapped stop flag 0 times; a host-flag run must read it
// > 0 times (else the counter is dead and a 0 on the device run proves nothing).
inline bool mapped_reads_ok(bool device_flag, unsigned long long reads) { return device_flag ? reads == 0 : reads > 0; }
// Refill test: median of the refilled last launch vs median of the same launch without refill (20 each).
// Within noise = |med_w - med_wo| <= max(2 x IQR_wo, 1% of med_wo).
inline double qtile(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[(size_t)std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5))];
}
inline bool refill_ok(const std::vector<double>& with, const std::vector<double>& without) {
    if (with.empty() || without.empty()) return false;
    const double mw = qtile(with, 0.5), mo = qtile(without, 0.5), iqr = qtile(without, 0.75) - qtile(without, 0.25);
    return std::fabs(mw - mo) <= std::max(2.0 * iqr, 0.01 * mo);
}

inline int selftest_t() {
    int bad = 0;
    auto expect = [&](const char* name, bool got, bool want) {
        const bool ok = got == want;
        printf("%s selftest T: %s (got %d, want %d)\n", ok ? "PASS" : "FAIL", name, (int)got, (int)want);
        bad += !ok;
    };
    bool pin; std::string why;
    const std::string u = "GPU-1a2b3c4d-0000-1111-2222-333344445555";
    expect("uuid exact pin", uuid_check(u, "GPU-1a2b3c4d-0000-1111-2222-333344445555", pin, why), true);
    expect("uuid prefix pin", uuid_check(u, "GPU-1a2b3c4d", pin, why), true);
    expect("uuid first of list", uuid_check(u, "GPU-1a2b3c4d,GPU-ffff0000", pin, why), true);
    expect("PLANTED uuid mismatch", uuid_check(u, "GPU-ffff0000-0000-1111-2222-333344445555", pin, why), false);
    expect("PLANTED uuid short pin GPU-", uuid_check(u, "GPU-", pin, why), false);
    expect("uuid no pin (index)", uuid_check(u, "3", pin, why) && !pin, true);
    expect("nan clean", nan_check(0, true), true);
    expect("PLANTED nan present", nan_check(7, true), false);
    expect("PLANTED nan count never ran", nan_check(0, false), false);
    // spin windows: burst span [1000, 17100000]; sixteen 1 ms windows inside at 1.98 cyc/ns (min is 15)
    const unsigned H = kSpinHdr;
    unsigned long long o[kSpinHdr + 3 * 20] = {0};
    o[1] = 16; o[2] = 0; o[3] = 5; o[4] = 32;
    for (int w = 0; w < 16; ++w) { o[H + 3 * w] = 1001000ull + 1000000ull * (w + 1); o[H + 1 + 3 * w] = 1980000ull; o[H + 2 + 3 * w] = 1000000ull; }
    SpinA s = spin_a_reduce(o, 20, 1000, 17100000);
    expect("spin valid, 16 windows, cpn 1.98", s.valid && s.n_in == 16 && std::fabs(s.cpn_med - 1.98) < 1e-9, true);
    o[1] = 14;   // planted: one short of kSpinMinWin (cover 14/17.1 = 0.82 still passes, so only the count rejects)
    expect("PLANTED spin 14 windows (< 15)", spin_a_reduce(o, 20, 1000, 17100000).valid, false);
    o[1] = 16;
    unsigned long long st[kSpinHdr + 3 * 8] = {0};   // starved: the only window starts after the span ends
    st[1] = 1; st[H] = 6000000ull; st[H + 1] = 1980000ull; st[H + 2] = 1000000ull;
    expect("PLANTED spin starved past span", spin_a_reduce(st, 8, 1000, 4000000).valid, false);
    o[2] = 1;
    expect("PLANTED spin guard hit", spin_a_reduce(o, 20, 1000, 17100000).valid, false);
    unsigned long long z[kSpinHdr] = {0, 0, 0, 0, 0};
    expect("PLANTED spin zero windows", spin_a_reduce(z, 0, 1000, 4000000).valid, false);
    const std::vector<unsigned> Aset = {0, 2, 4, 5, 6};
    expect("spin smid on A", smid_in(5, Aset), true);
    expect("PLANTED spin smid off A", smid_in(7, Aset), false);
    expect("mapped reads: device run 0", mapped_reads_ok(true, 0), true);
    expect("PLANTED mapped reads: device run 3", mapped_reads_ok(true, 3), false);
    expect("mapped reads: host run > 0 (positive control)", mapped_reads_ok(false, 120), true);
    expect("PLANTED mapped reads: host run 0 (counter dead)", mapped_reads_ok(false, 0), false);
    expect("refill timing equal", refill_ok({1.00, 1.01, 0.99, 1.00, 1.02}, {1.00, 1.01, 1.00, 0.99, 1.01}), true);
    expect("PLANTED refill timing +10%", refill_ok({1.10, 1.11, 1.09, 1.10, 1.12}, {1.00, 1.01, 1.00, 0.99, 1.01}), false);
    expect("stop-dev covers stream", stop_dev_applies(SSK_STREAM), true);
    expect("stop-dev covers occupy", stop_dev_applies(SSK_OCCUPY), true);
    expect("stop-dev covers chase", stop_dev_applies(SSK_CHASE), true);
    expect("stop-dev n/a for host-launched gemm", stop_dev_applies(SSK_GEMM), false);
    printf("SELFTEST_T %s\n", bad ? "FAIL" : "PASS");
    return bad;
}
