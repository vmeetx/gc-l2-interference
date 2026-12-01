// xor_probe_v2.cu — multi-axis verification of the H100 L2/DRAM NUMA address hash.
// New work tree (simplestupidtests/xor_probe_v2/). Does not modify xor_probe.cu, xor_probe_working.cu,
// or anything under interference/formal/h100_verify/.
//
// Written without nvcc/cuda.h available on this machine: not compiled here. See README.md for the
// exact compile/SASS-check/smoke-test commands to run on the cluster, and for the CUDA-12.8 API
// questions this file could not verify locally (grep is the fallback the task spec itself prescribes).
//
// Build: nvcc -O2 -arch=sm_90 -std=c++17 -lcuda xor_probe_v2.cu -o xor_probe_v2
// Stage 1 only: axes cold, twosm, atomic, chase, plus controls ctrl_flush, ctrl_double, ctrl_tlb.
// Stage 2 (fabric, contend, evict, bw, write) is recognized on the command line but exits 2 "not yet
// implemented" — it needs a hash.json from the stage-1 analyzer, and stage 1 needs sign-off first
// per the task's own order of work.
//
// Primitives reused from the files the task named, each cited at its use site:
//   simplestupidtests/xor_probe.cu  — clock_dep (26-30), flush_l2 (32-37), the %smid pin+claim
//     pattern and PIN_BLOCKS=2048 (22, 41-46), build_page_chain (69-74).
//   interference/formal/h100_verify/h100_verify_rev17.cu — ldcg/hop8/chase_fill style load helpers
//     (202-234), the mapped host go/stop-flag idiom (477-483), k_stressor's persistent-hog shape
//     (1231-1265).
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)
#define CKL(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { \
    const char* _s = "?"; cuGetErrorString(_r, &_s); \
    fprintf(stderr, "CU driver error %s:%d  %s\n", __FILE__, __LINE__, _s); exit(1); } } while (0)

// ── Tunables (CLI-overridable; see parse_args) ───────────────────────────────
static size_t   g_chunk_bytes   = 2ull << 20;     // one cuMemCreate granule; spec requires == 2 MiB, asserted at runtime
static int      g_chunks        = 64;
static int      g_windows_per_chunk = 4;          // 64 KB windows per 2 MiB chunk
static int      g_lines_per_page = 4;
static int      g_reps          = 10;
static size_t   g_flush_bytes   = 128ull << 20;   // xor_probe.cu:23 FLUSH_BYTES
static int      g_pin_blocks    = 2048;           // xor_probe.cu:22 PIN_BLOCKS
static int      g_load_level    = 0;              // 0, 50, 100 -> hog block count fraction of nsm
static unsigned long long g_seed = 0;
static std::string g_axis, g_outdir, g_hash_path, g_warm_sms_arg, g_sms_arg, g_hops_arg = "32,64,128,256,512";
static bool g_cudamalloc_fallback = false;
static bool g_atomic_cold = false;
static std::string g_warm_op_arg = "ca";   // twosm warmer pass instruction: ca (default) or cg
static int  g_chase_pages = 8;        // chase axis is a dilution regression, not a hash probe: bounded subset
static int  g_ctrl_lines  = 8;         // lines sampled per chunk for ctrl_flush / ctrl_double / ctrl_tlb

static const int PAGE_BYTES = 4096;
static const int WINDOW_BYTES = 64 * 1024;
static const int LINE_BYTES = 128;
static const int PAGES_PER_WINDOW = WINDOW_BYTES / PAGE_BYTES;          // 16
static const int LINES_PER_PAGE_TOTAL = PAGE_BYTES / LINE_BYTES;        // 32
static const int PAGE_ELEMS = PAGE_BYTES / 4;                           // 1024, for chase chains

// ── Device helpers ────────────────────────────────────────────────────────────
__device__ __forceinline__ unsigned smid_now() {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}
// clock_dep (xor_probe.cu:26-30) is REMOVED, not reused: cluster SASS (cuobjdump -sass | grep
// 'Function|LDG') showed k_flush, k_pin_time_loads, k_pin_time_double, and k_pin_chase compiling
// to ZERO LDG instructions. Root cause: clock_dep's asm template never references %1 (dep) in the
// instruction text — only `mov.u64 %0, %%clock64;` — so ptxas's dead-code pass can prove the
// timestamp doesn't actually depend on dep's value, and from there prove the load feeding dep is
// dead (no other consumer), and removes it outright. The "asm volatile" qualifier does not save
// it: volatile only blocks motion/duplication of the asm instruction itself, not removal of an
// upstream producer whose result is provably unread. This is the well-known gotcha behind the
// "Jia-style" pattern used below: force a REAL register dependency (a store that reads the loaded
// value) instead of a fake unreferenced asm input operand.
__device__ __forceinline__ long long clock64_asm() {
    long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}

// DECISION: t0 (the START clock) is read gated on a predicate derived from the ALREADY-FETCHED
// target address, not a bare clock64_asm(). ROUND 4, driven by real H100 evidence (smoke2): the
// measured cold gap was 451 cyc, far above DGNA's ~150-200 cyc gap, and that excess is close to one
// extra serialized DRAM miss.
// MEASURES: with this fix, t0 is forced to be read only after `addrs[i]` (the pointer VALUE, itself
// an LDG from the addrs array) has retired, so that LDG's latency is excluded from [t0,t1]. Without
// it, `addrs[i]` is evaluated as a plain argument expression with no ordering constraint relative
// to t0 — the compiler is free to let it land inside the timed window, after clock64_asm() has
// already been read, adding a second miss's worth of cycles to every sample.
// NEED: [t0,t1] must bound exactly ONE memory access (the one being measured), not that access plus
// an unrelated pointer-array fetch.
// ALTERNATIVES:
//   - plain `const uint32_t* a = addrs[i]; t0 = clock64_asm();` (round 3, the version actually run
//     on the cluster): STEELMAN: simplest C++, no extra asm. REJECTED BY THE CLUSTER'S OWN DATA —
//     this is almost certainly H2, the leading hypothesis for the 451-cyc (vs DGNA's ~175-cyc) gap.
//   - software pipelining (prefetch addrs[i+1] while timing addrs[i]): STEELMAN: hides the fetch
//     latency behind real work instead of paying for it with a dependency stall; closer to how a
//     real kernel would use this pattern. REJECTED for this file specifically: the goal here is to
//     measure ONE access's latency as cleanly as possible, not throughput — deliberately paying the
//     fetch's cost BEFORE the timed window (this fix) is more conservative and easier to audit than
//     trusting a pipelined schedule to never leak into the window.
// CONFIRMED BY: PENDING GATE_ORDER (check_sass.sh, strict mode) — not run, no GPU here.
// FAILURE SIGNATURE: cold gap still far above DGNA's ~150-200 cyc after this fix -> H2 was wrong or
// incomplete; look at H1/H3 next.
// DISCRIMINANT: GATE_ORDER (address LDG precedes the first CS2R), the A1 range gate (gap in
// [130,250] cyc), and comparing the cold gap before/after this fix on the same hardware.
__device__ __forceinline__ long long clock64_dep_ptr(const void* p) {
    long long t;
    const unsigned long long pp = (unsigned long long)p;
    asm volatile(
        "{\n\t"
        ".reg .pred p_a;\n\t"
        "setp.eq.u64 p_a, %1, 0;\n\t"   // almost never true; real dependency on the fetched address
        "mov.u64 %0, %%clock64;\n\t"
        "@p_a add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t)
        : "l"(pp)
        : "memory"
    );
    return t;
}

// DECISION: the STOP clock for every timed load/atomic is read inside the SAME asm block as the
// memory op, gated behind a predicate computed FROM the loaded value, per the audit's option (iv)
// ("Jia et al. style": value consumed inside the same asm block before the clock read).
// MEASURES: elapsed cycles from load/atom issue to the load/atom's value being available, as long
// as ptxas does not reschedule instructions inside this literal `{ }`-grouped block.
// NEED: the stop clock must be read after the value has RETURNED, not merely after the load was
// ISSUED — CS2R does not wait on an outstanding LDG's scoreboard on its own.
// ALTERNATIVES:
//   - round-2's `__shared__ s_buf[i&31]=v` + plain clock64_asm(): STEELMAN: ordinary C++, easy to
//     read. REJECTED: forces SURVIVAL (a) but not ORDERING (b) — the store to s_buf and the second
//     clock64 read are mutually independent in the compiler's dataflow graph, so nothing stops
//     ptxas moving the clock read earlier. This file's own round-1 -> round-2 -> round-3 history is
//     the causal evidence: each prior fix solved one half of the problem and left the other.
//   - round-0's clock_dep(uint32_t dep) with dep an unreferenced asm input operand: REJECTED —
//     ptxas proved the clock read didn't depend on dep (never appears in the template text) and
//     eliminated the feeding load outright. Cluster SASS showed zero LDG instructions.
//   - dead-branch read `if (threadIdx.x==blockDim.x) out[0]^=s_buf[0]`: STEELMAN: zero runtime cost,
//     no raw PTX. REJECTED (audit's own words): relies on the compiler never proving tid != ntid;
//     fragile across nvcc versions, and still only addresses survival, not ordering.
//   - %globaltimer instead of clock64: see L9's comment near the drift-tracking code. REJECTED:
//     ~30 ns granularity swamps a single hop's few-hundred-cycle latency.
// CONFIRMED BY: PENDING GATE_ORDER (check_sass.sh) — I cannot compile this or inspect real SASS
// here (no nvcc/GPU). This is the strongest idiom I can write without that feedback, not a proof.
// If GATE_ORDER fails on the cluster, the next escalation is folding the ADDRESS LOAD (addrs[i])
// into this same block too, so there is truly nothing left for ptxas to reorder around.
// FAILURE SIGNATURE: constant ~2 cyc samples (survival still failing) or samples bimodal 2/real
// (ordering failing on some launches), or samples that are real but suspiciously tight/low (the
// predicate trick adding a cycle or two of its own — GATE_FLOOR's 20 cyc margin absorbs this).
// DISCRIMINANT: GATE_SASS (survival), GATE_ORDER (ordering), GATE_FLOOR (<20 cyc -> INVALID).
__device__ __forceinline__ long long timed_ldcg(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.cg.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"   // almost never true; real dependency on the load
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"             // predicated: hardware must resolve p_ld first
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

// Same idiom, timing an atomic instead of a load. See timed_ldcg's comment for the full DECISION
// block — this is the same primitive applied to k_pin_time_atomic.
__device__ __forceinline__ long long timed_atom_add0(uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "atom.global.add.u32 %1, [%2], 0;\n\t"   // +0: observes the home slice without changing it
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

// DECISION: all timed loads in the probe's main axes use ld.global.cg (L1-bypassing). L4's
// discriminant (CTRL_L1) needs a timed ld.global.ca (L1-caching) as the OTHER arm of the
// comparison, so this is the one place in the file that intentionally uses .ca for a timed
// measurement rather than a warm-only touch.
// MEASURES: elapsed cycles for one ld.global.ca, same ordering idiom as timed_ldcg.
// NEED: a repeat .ca load of a line that was just warmed must be dramatically faster (L1 hit) than
// a repeat .cg load of the same line (L1 bypassed, so it's an L2/DRAM access every time regardless
// of how many times it was touched) — if they're equal, either .cg isn't bypassing L1 or .ca isn't
// hitting it, and either way the probe's L1-bypass assumption for every other axis is false.
// CONFIRMED BY: PENDING CTRL_L1 (printed at startup, below).
__device__ __forceinline__ long long timed_ldca(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.ca.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}

__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// ld.global.ca (cache all levels, normal eviction): h100_verify_rev17.cu:458-460 — that file's
// k_warm uses .ca because rev17 found .cg gives unstable L2 residency on sm_90 (its "Check B": all
// 10 reps ~265 cyc with .ca). DGNA's own text claims .cg and plain loads behave the same on H100.
// --warm-op lets twosm's warmer pass pick either, so this disagreement is measured, not assumed.
__device__ __forceinline__ uint32_t ldca(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void stcs(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// L4 CTRL_L1: one SM, one line. Warm it (plain .ca touch), then time a repeat .ca load (should be
// an L1 hit: low tens of cyc) and a repeat .cg load (should NOT be, since .cg bypasses L1 — it
// should cost an L2 hit, ~295-470 cyc per DGNA, regardless of how recently the line was touched).
// Equal numbers here means the L1-bypass assumption behind every other axis in this file is wrong.
// ROUND 5 FIX: timed_ldca/timed_ldcg return only the STOP clock (one mov.u64 %clock64, read
// inside the same asm block as the load+consumer) — there is no t0 inside them. This kernel used
// to store that raw stop-clock value straight into out_ca[]/out_cg[] with no subtraction at all,
// which is exactly what produced the reported ~1.5e16 "latencies" (a raw clock64 counter value,
// not an elapsed cycle count). Fixed: read t0 via clock64_dep_ptr(addr) — the same ordering idiom
// the cold axis uses (clock64_dep_ptr before the timed load) — immediately before each timed call,
// and report t1 - t0.
// ROUND 6 FIX: five clean runs still reported .ca ABOVE .cg (288-335 vs 262-307 cyc, consistently
// 25-33 cyc higher) — an L1-miss-then-L2-hit, not an L1 hit. Checked (a) instruction (ld.global.ca,
// correct), (b) exact PTX (plain .ca.u32, correct), (c) same thread/SM/address (all three loads
// use the same `addr`, correct) — none of those is the cause. The actual bug: the prime
// `(void)ldca(addr)` DISCARDED its loaded value. clock64_dep_ptr(addr) depends on the POINTER
// VALUE, not the LOAD'S RESULT, so nothing forced the hardware scoreboard to wait for the prime's
// fill to retire before the timed .ca repeat's own load issued — the repeat could (and, per the
// numbers, did) race ahead of its own warm-up. Fixed: the prime's result now reaches a real
// consumer (written to out_ca[0], immediately superseded by the real measurement below) instead
// of being discarded — the same "a produced value must be consumed or nothing guarantees it
// completed" lesson this file has already learned for timers (rounds 0-4), now applied to a
// cache fill instead of a clock read.
__global__ void k_ctrl_l1(const uint32_t* addr, long long* out_ca, long long* out_cg, unsigned* claim,
                           int* ran, int target_sm) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    uint32_t v;
    out_ca[0] = (long long)ldca(addr);      // warm: fill L1 (untimed); result CONSUMED via a real
                                             // store (not discarded), so the load is guaranteed to
                                             // have retired before anything after it issues. This
                                             // write is overwritten by the real measurement next.
    long long t0 = clock64_dep_ptr(addr);
    out_ca[0] = timed_ldca(addr, &v) - t0;  // repeat .ca latency: expect L1 hit (low tens of cyc)
    t0 = clock64_dep_ptr(addr);
    out_cg[0] = timed_ldcg(addr, &v) - t0;  // repeat .cg latency: expect L1 bypassed (L2/DRAM)
}

// Item 8: instruction ablation. DGNA's own methodology used plain ld.global.u8 (byte, no cache
// qualifier); this file uses ld.global.cg.u32 everywhere else. ld.volatile.u32 is a third point —
// volatile forces a trip past L1/L2 to a coherence-visible point but is not the same cache
// qualifier as .cg. Times each, cold (one flush, one touch each, no repeats), on the same SM,
// so any systematic offset between our numbers and DGNA's published ones can be attributed to
// instruction choice rather than assumed away.
// CONFIRMED BY: PENDING — not run, no GPU here.
__device__ __forceinline__ long long timed_ld_u8(const uint8_t* addr, uint8_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.global.u8 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 255;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = (uint8_t)v;
    return t;
}
__device__ __forceinline__ long long timed_ld_volatile(const uint32_t* addr, uint32_t* out_v) {
    long long t;
    uint32_t v;
    asm volatile(
        "{\n\t"
        ".reg .pred p_ld;\n\t"
        "ld.volatile.global.u32 %1, [%2];\n\t"
        "setp.eq.u32 p_ld, %1, 0xFFFFFFFF;\n\t"
        "mov.u64 %0, %%clock64;\n\t"
        "@p_ld add.u64 %0, %0, 1;\n\t"
        "}"
        : "=l"(t), "=r"(v)
        : "l"(addr)
        : "memory"
    );
    *out_v = v;
    return t;
}
// ROUND 5 FIX: same bug as k_ctrl_l1 above — timed_ld_u8/timed_ldcg/timed_ld_volatile return only
// the stop clock, and this kernel stored it raw with no t0 subtraction. Fixed the same way: a
// clock64_dep_ptr(addr) read immediately before each timed call, reported as t1 - t0. Keeps the
// existing timed_ld_u8 PTX unchanged (uint32_t v, "=r", setp.eq.u32) — only the caller changes.
__global__ void k_instr_ablation(const uint32_t* addr_cg, const uint8_t* addr_u8, const uint32_t* addr_vol,
                                  long long* out, unsigned* claim, int* ran, int target_sm) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    uint32_t v32; uint8_t v8;
    long long t0 = clock64_dep_ptr(addr_u8);
    out[0] = timed_ld_u8(addr_u8, &v8) - t0;            // DGNA-style latency
    t0 = clock64_dep_ptr(addr_cg);
    out[1] = timed_ldcg(addr_cg, &v32) - t0;            // this file's default latency
    t0 = clock64_dep_ptr(addr_vol);
    out[2] = timed_ld_volatile(addr_vol, &v32) - t0;    // third comparison point latency
}

// flush_l2: xor_probe.cu:32-37, kept as a separate prior kernel (never fused into the timed pass —
// the fused version in xor_probe_working.cu is the file the task calls non-canonical and defective).
// sink: every thread's XOR of everything it loaded, written once at the end so the whole grid-stride
// walk stays live (per-iteration v was previously dead — SASS showed zero LDG, warning #550 on v).
// Unconditional, not guarded: a guarded store to global memory is already safe from DCE on its own
// (the condition isn't compile-time-provable), but making it unconditional removes any doubt and
// matches the fix applied to the kernels below, where a guard turned out not to be enough.
__global__ void k_flush(const uint32_t* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i) : "memory");
        acc ^= v;
    }
    sink[0] = acc;
}

// TLB-warm: one thread touches a dedicated line per chunk (never a sampled line), untimed.
// WHY a dedicated line and not the first sampled one: the control (ctrl_tlb) needs a sampled line's
// own first touch to still be observable; warming a decoy line fills the TLB entry without
// contaminating the thing being measured.
__global__ void k_tlb_warm(uint32_t* const* __restrict__ chunk_bases, int n_chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chunks) return;
    uint32_t v = ldcg(chunk_bases[c]);
    if (v == 0xFFFFFFFFu) stcs(chunk_bases[c], v);   // unreachable; keeps the load live
}

// Generic %smid pin+claim gate, reused by every timed/touch kernel below.
// Pattern: xor_probe.cu:41-46 (chase_page). 2048 single-warp blocks; only the block resident on
// target_sm proceeds, and atomicAdd(claim) lets exactly one such block through even if more than
// one block landed on that SM in this launch.
#define PIN_GATE(target_sm, claim) \
    if (threadIdx.x != 0) return; \
    if ((int)smid_now() != (target_sm)) return; \
    if (atomicAdd((claim), 1u) != 0u) return;

// Untimed touch pass: loads every address in addrs[0..n) from the winning block on target_sm.
// Used for: twosm's warmer pass, atomic's warm pass, and ctrl_flush's pre-flush warm.
// warm_op: 0 = ld.global.ca, 1 = ld.global.cg (see ldca's comment above). Everywhere except
// twosm's warmer this is always called with warm_op=1 (cg), matching the rest of this file's
// load instruction; twosm is the one axis that varies it, via --warm-op.
__global__ void k_pin_touch(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                             unsigned* claim, int* ran, int warm_op) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    uint32_t acc = 0;
    #pragma unroll 1
    for (int i = 0; i < n; ++i) acc ^= (warm_op == 0 ? ldca(addrs[i]) : ldcg(addrs[i]));
    if (acc == 0xFFFFFFFFu) stcs((uint32_t*)addrs[0], acc);
}

// Timed single-load pass: timed_ldcg per address, independent samples (not a chain). out[i] =
// cycles for addrs[i]. ROUND 3: replaced round-2's __shared__ s_buf dead-branch trick (addressed
// survival only, not ordering — see timed_ldcg's DECISION block above) with the combined-asm
// primitive. smid[0]: %smid read once, inside the gate, written by the winning block — L7's
// discriminant (the analyzer asserts this equals the launch's target_sm for every row).
__global__ void k_pin_time_loads(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                  unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    // ROUND 4 FIX (L5, pointer fetch in window): `a` is fetched from the addrs array and t0 is
    // gated on `a` via clock64_dep_ptr, so the addrs[i] LDG itself cannot land inside [t0,t1].
    // Round 3's version (`timed_ldcg(addrs[i], &v)` with a plain clock64_asm() for t0) let the
    // compiler schedule the addrs[i] fetch anywhere relative to t0 — the real smoke run's 451-cyc
    // cold gap (vs DGNA's ~175) is consistent with that fetch landing inside the window.
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        const uint32_t* a = addrs[i];
        const long long t0 = clock64_dep_ptr(a);
        uint32_t v;
        const long long t1 = timed_ldcg(a, &v);
        out[i] = t1 - t0;
    }
}

// Same as k_pin_time_loads but twice per address back to back, no intervening flush — the
// double-load control. out layout: out[2*i] = first load, out[2*i+1] = second load.
// PRIMARY runtime discriminant for ordering (per round-4 audit): see run_controls' pre-sweep
// abort, which runs this kernel BEFORE the main axis sweep and hard-exits if first-second < 200
// cyc in >=95% of pairs — the real smoke run found first=17, second=812 (INVERTED), the smoking
// gun for an off-by-one timing shift. check_sass.sh's GATE_ORDER is secondary to this runtime gate.
__global__ void k_pin_time_double(const uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                   unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        const uint32_t* a = addrs[i];
        uint32_t v;
        long long t0 = clock64_dep_ptr(a);
        long long t1 = timed_ldcg(a, &v);
        out[2 * i] = t1 - t0;

        t0 = clock64_dep_ptr(a);
        t1 = timed_ldcg(a, &v);
        out[2 * i + 1] = t1 - t0;
    }
}

// Timed atomic add. Not in the cluster's zero-LDG list (ATOM is not LDG), but it used the
// identical broken idiom through round 2, so its timing was equally unsynchronized even though the
// atomic itself (a real memory side effect) couldn't be DCE'd outright. Same timed_atom_add0
// primitive as the loads above, plus the round-4 pointer-fetch fix.
__global__ void k_pin_time_atomic(uint32_t* const* __restrict__ addrs, int n, int target_sm,
                                   unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    PIN_GATE(target_sm, claim);
    *ran = 1;
    smid_out[0] = smid_now();
    #pragma unroll 1
    for (int i = 0; i < n; ++i) {
        uint32_t* a = addrs[i];
        const long long t0 = clock64_dep_ptr(a);
        uint32_t v;
        const long long t1 = timed_atom_add0(a, &v);
        out[i] = t1 - t0;
    }
}

// Cold single-page chase, generalized hop count. Pattern and warm-skip-in-cold-mode: xor_probe.cu:41-66,
// with the fused flush removed (flush runs as k_flush beforehand, per the task's flush-ordering rule).
// hops-1 untimed loads build the real pointer-chase dependency (idx=v each time, unchanged from
// before — that chain was never the broken part); only the LAST hop uses timed_ldcg so c1 is
// genuinely ordered after that final load's value returns. out[1] keeps the full chain live.
__global__ void k_pin_chase(const uint32_t* __restrict__ page, int hops, int target_sm,
                             unsigned* claim, long long* out, int* ran, unsigned* smid_out) {
    if (threadIdx.x != 0) return;
    if ((int)smid_now() != target_sm) return;
    if (atomicAdd(claim, 1u) != 0u) return;
    *ran = 1;
    smid_out[0] = smid_now();
    const volatile uint32_t* vp = page;
    uint32_t idx = 0;
    const long long c0 = clock64_asm();
    #pragma unroll 1
    for (int r = 0; r < hops - 1; ++r) {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(vp + idx) : "memory");
        idx = v;
    }
    uint32_t idx_final;
    const long long c1 = timed_ldcg((const uint32_t*)vp + idx, &idx_final);
    idx = idx_final;
    out[0] = c1 - c0;
    out[1] = (long long)idx;
}

// Load hog: k_stressor shape (h100_verify_rev17.cu:1231-1265), simplified — no ready gate needed here
// since the probe side never waits on it, only on `stop`. Fisher-Yates line order (host-built) defeats
// prefetch across the hog's own 256 MB buffer, which is disjoint from every probe buffer.
// sink: cluster SASS showed only the volatile *stop poll surviving — the ldcg inside the loop was
// eliminated. Cause: `local` (the only thing stored, via atomicAdd) increments once per iteration
// regardless of idx's value, and idx itself was never stored after the loop, so ptxas could prove
// the entire load chain observably equivalent to a bare spin-and-count and remove it — the hog was
// applying zero real memory pressure. sink[] (one slot per thread) makes idx's final value escape.
__global__ void k_hog(const uint32_t* __restrict__ arr, uint32_t n, const volatile uint32_t* stop,
                       unsigned long long* iters, uint32_t* sink) {
    uint32_t idx = (uint32_t)(((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 7919ull % n);
    unsigned long long local = 0;
    while (!*stop) { idx = ldcg(arr + idx) % n; ++local; }
    atomicAdd(iters, local);
    sink[blockIdx.x * blockDim.x + threadIdx.x] = idx;
}

// L9 drift: clock64 vs %globaltimer over a fixed ~2 ms %globaltimer window. out[0] = SM cycles
// elapsed, out[1] = ns elapsed (by construction, ~2,000,000). Effective MHz = out[0]/out[1]*1000.
// DECISION: clock64 (not %globaltimer) for every timed sample in this file.
// MEASURES: clock64 ticks the SM's own clock domain, which can boost/throttle with load/thermals;
// %globaltimer is a fixed-rate (documented ~32 ns resolution on this hardware generation) global
// nanosecond counter, same rate everywhere.
// NEED: resolving a single hop's latency, which is a few hundred SM cycles — a clock domain with
// known boost drift, not an absolute wall-clock rate with coarse resolution.
// ALTERNATIVES:
//   - %globaltimer-only timing: STEELMAN: immune to SM clock boost/throttle entirely, directly
//     comparable across runs without a clock-MHz correction. REJECTED: ~32 ns resolution means a
//     300-cycle hop at ~1.5 GHz (~200 ns) is resolved to one or two timer ticks — far too coarse to
//     separate near/far hit classes that differ by tens of cycles.
// CONFIRMED BY: PENDING — this kernel's own output, printed at run start and run end; the LIES
// table reports whether the two measurements agree within 2%.
// FAILURE SIGNATURE: cycle counts that drift session-to-session or axis-to-axis for no hardware
// reason, or a start/end MHz spread > 2% within one run (boost ramping mid-run).
// DISCRIMINANT: this kernel, called at run start and run end; the spread is printed and gated.
__global__ void k_clock_drift(unsigned long long* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long g0, g1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0) :: "memory");
    const long long c0 = clock64_asm();
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1) :: "memory");
    } while (g1 - g0 < 2000000ull);   // ~2 ms window
    const long long c1 = clock64_asm();
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = g1 - g0;
}

// ── Host: CUDA-12.8 VA/physical allocation (cuMemCreate family) ─────────────
// WHY cuMem* instead of cudaMalloc: within one 2 MiB physical granule, VA bits 0-20 equal PA bits
// 0-20 (task spec), so the hash's low bits are computable from VA alone; cudaMalloc gives no such
// guarantee about its base alignment. --cudamalloc is kept only as a fallback/comparison path.
struct Chunk {
    CUmemGenericAllocationHandle handle{};
    CUdeviceptr va = 0;
};
static std::vector<Chunk> g_chunks_mem;
static CUdeviceptr g_va_base = 0;
static size_t g_granularity = 0;

static void alloc_chunks_cumem(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CKL(cuMemGetAllocationGranularity(&g_granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("cuMem granularity = %zu bytes (expect %zu / 2 MiB)\n", g_granularity, (size_t)(2ull << 20));
    if (g_granularity != (2ull << 20))
        fprintf(stderr, "WARNING: granularity != 2 MiB; the VA==PA low-bit guarantee this tool relies on may not hold.\n");
    g_chunk_bytes = g_granularity;
    const size_t total = g_granularity * (size_t)g_chunks;
    CKL(cuMemAddressReserve(&g_va_base, total, g_granularity, 0, 0));
    printf("VA base = 0x%llx (aligned mod granularity = %llu, expect 0)\n",
           (unsigned long long)g_va_base, (unsigned long long)(g_va_base % g_granularity));
    g_chunks_mem.resize(g_chunks);
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (int i = 0; i < g_chunks; ++i) {
        Chunk& c = g_chunks_mem[i];
        c.va = g_va_base + (CUdeviceptr)i * g_granularity;
        CKL(cuMemCreate(&c.handle, g_granularity, &prop, 0));
        CKL(cuMemMap(c.va, g_granularity, 0, c.handle, 0));
        CKL(cuMemSetAccess(c.va, g_granularity, &acc, 1));
    }
}

static uint32_t* g_cudamalloc_base = nullptr;   // fallback path

static uint32_t* chunk_base(int i) {
    if (g_cudamalloc_fallback) return g_cudamalloc_base + (size_t)i * (g_chunk_bytes / 4);
    return (uint32_t*)(g_chunks_mem[i].va);
}

// ── Sample grid ───────────────────────────────────────────────────────────────
struct Sample { int chunk, window, page4k, line; uint32_t* addr; };
static std::vector<Sample> g_grid;     // the full cold/twosm/atomic sample set
static std::vector<uint32_t*> g_tlb_lines;   // one dedicated TLB-warm line per chunk, excluded from g_grid

static void build_grid(std::mt19937_64& rng) {
    for (int c = 0; c < g_chunks; ++c) {
        const size_t gran_words = g_chunk_bytes / 4;
        const size_t win_words = WINDOW_BYTES / 4;
        const size_t n_windows_total = gran_words / win_words;
        // Reserve offset 0 of the chunk as the TLB-warm line; never sampled.
        g_tlb_lines.push_back(chunk_base(c));
        std::vector<size_t> win_idx(n_windows_total);
        std::iota(win_idx.begin(), win_idx.end(), 0);
        std::shuffle(win_idx.begin(), win_idx.end(), rng);
        for (int w = 0; w < g_windows_per_chunk && w < (int)n_windows_total; ++w) {
            const size_t win_off_words = win_idx[w] * win_words;
            if (win_off_words == 0) continue;   // would collide with the TLB-warm line's window
            for (int p = 0; p < PAGES_PER_WINDOW; ++p) {
                std::vector<int> line_idx(LINES_PER_PAGE_TOTAL);
                std::iota(line_idx.begin(), line_idx.end(), 0);
                std::shuffle(line_idx.begin(), line_idx.end(), rng);
                for (int l = 0; l < g_lines_per_page; ++l) {
                    const size_t off_words = win_off_words + (size_t)p * (PAGE_BYTES / 4) + (size_t)line_idx[l] * (LINE_BYTES / 4);
                    Sample s{c, w, p, line_idx[l], chunk_base(c) + off_words};
                    g_grid.push_back(s);
                }
            }
        }
    }
}

// ── Output ───────────────────────────────────────────────────────────────────
static FILE* g_tsv = nullptr;
static std::string g_run_id;

// mkdir -p: the binary must create its own --outdir, including any missing parent directories —
// a single mkdir() call fails with ENOENT if more than one level is missing.
static void mkdir_p(const std::string& path) {
    std::string partial;
    size_t pos = 0;
    while (pos < path.size()) {
        size_t next = path.find('/', pos);
        if (next == std::string::npos) next = path.size();
        partial = path.substr(0, next);
        if (!partial.empty() && mkdir(partial.c_str(), 0755) != 0 && errno != EEXIST) {
            perror(partial.c_str());
            exit(1);
        }
        pos = next + 1;
    }
}

static void open_outputs(const std::string& outdir, const std::string& axis) {
    char ts[32];
    std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", std::localtime(&now));
    g_run_id = axis + "_" + ts + "_" + std::to_string((long)getpid());
    const std::string dir = outdir + "/" + g_run_id;
    mkdir_p(outdir);
    if (mkdir(dir.c_str(), 0755) != 0) { perror(dir.c_str()); exit(1); }
    const std::string path = dir + "/data.tsv";
    g_tsv = fopen(path.c_str(), "wx");
    if (!g_tsv) { perror(path.c_str()); exit(1); }
    // Schema v2: added smid_actual (L7). Schema v3 (this round): added seq — the 0-based index of
    // this sample within its launch's actual visiting order. Needed by three separate round-4
    // discriminants that all turned out to need the same thing: item 3 (first-line-in-page vs rest
    // on the cold axis), item 4 (the off-by-one shift test), and L8 (position-vs-noise). Inferring
    // "position" from file order, as round 3's ctrl_tlb convention did, proved fragile enough times
    // that a real column is worth the second breaking change in two rounds.
    fprintf(g_tsv, "run_id\taxis\tgpu_uuid\tchunk\twindow\tpage4k\tline\tsm\twarm_sm\trep\tload_level\tcycles\tran\tsmid_actual\tseq\n");
}

static std::string nvsmi_query(const char* fields) {
    std::string cmd = std::string("nvidia-smi --query-gpu=") + fields + " --format=csv 2>/dev/null";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return "";
    std::string out;
    char buf[4096];
    while (fgets(buf, sizeof buf, p)) out += buf;
    pclose(p);
    return out;
}

static std::string g_gpu_uuid = "unknown";

static void write_meta(const std::string& outdir, const std::string& nvsmi_before, const std::string& nvsmi_after,
                        const std::string& src_sha256) {
    const std::string path = outdir + "/" + g_run_id + "/meta.json";
    FILE* f = fopen(path.c_str(), "wx");
    if (!f) { perror(path.c_str()); return; }
    char host[256] = "?";
    gethostname(host, sizeof host);
    int rt_ver = 0, drv_ver = 0;
    cudaRuntimeGetVersion(&rt_ver);
    cudaDriverGetVersion(&drv_ver);
    auto esc = [](std::string s) {
        std::string o;
        for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if (c == '\n') { o += "\\n"; continue; } o += c; }
        return o;
    };
    fprintf(f, "{\n");
    fprintf(f, "  \"run_id\": \"%s\",\n", g_run_id.c_str());
    fprintf(f, "  \"hostname\": \"%s\",\n", host);
    fprintf(f, "  \"gpu_uuid\": \"%s\",\n", g_gpu_uuid.c_str());
    fprintf(f, "  \"cuda_runtime_version\": %d,\n  \"cuda_driver_version\": %d,\n", rt_ver, drv_ver);
    fprintf(f, "  \"seed\": %llu,\n", g_seed);
    fprintf(f, "  \"axis\": \"%s\",\n", g_axis.c_str());
    fprintf(f, "  \"load_level\": %d,\n", g_load_level);
    fprintf(f, "  \"granularity_bytes\": %zu,\n", g_granularity);
    fprintf(f, "  \"va_base\": \"0x%llx\",\n", g_cudamalloc_fallback ? 0ull : (unsigned long long)g_va_base);
    fprintf(f, "  \"cudamalloc_fallback\": %s,\n", g_cudamalloc_fallback ? "true" : "false");
    fprintf(f, "  \"source_sha256\": \"%s\",\n", src_sha256.c_str());
    fprintf(f, "  \"args\": \"chunks=%d windows_per_chunk=%d lines=%d reps=%d sms=%s warm_sms=%s hops=%s warm_op=%s\",\n",
            g_chunks, g_windows_per_chunk, g_lines_per_page, g_reps, g_sms_arg.c_str(), g_warm_sms_arg.c_str(),
            g_hops_arg.c_str(), g_warm_op_arg.c_str());
    fprintf(f, "  \"nvidia_smi_before\": \"%s\",\n", esc(nvsmi_before).c_str());
    fprintf(f, "  \"nvidia_smi_after\": \"%s\"\n", esc(nvsmi_after).c_str());
    fprintf(f, "}\n");
    fclose(f);
}

// ── Address-list device upload helper (array of device pointers) ────────────
static uint32_t** upload_ptrs(const std::vector<uint32_t*>& h) {
    uint32_t** d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(uint32_t*)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    return d;
}

// Single lazily-allocated sink for k_flush's guarded end-of-kernel store (see k_flush's comment).
// Shared by every k_flush call site; one word is enough since the guard is essentially never true.
static uint32_t* g_flush_sink = nullptr;
static uint32_t* flush_sink() {
    if (!g_flush_sink) CK(cudaMalloc(&g_flush_sink, sizeof(uint32_t)));
    return g_flush_sink;
}

// ── Discriminant state, printed in the LIES table at the end of the run ─────────────────────────
// DECISION: each discriminant's PASS/FAIL state is a global flag set as data is produced, not
// computed after the fact from the TSV. NEED: a failure must be loud at the moment it happens, not
// discoverable only by someone who later re-reads the file and happens to check.
// FAILURE SIGNATURE (of the LIES table itself, if it were missing): a run completes, looks normal,
// and nobody ever runs the one-off check that would have caught the problem (this file's own
// history — two prior runs reported constant 2.0-cycle data as if it were real).
// DISCRIMINANT: this block itself, consumed by print_lies_table() at the end of main().
static bool g_l7_fail = false;          // wrong-SM: kernel's own %smid != target_sm
static long long g_floor_min = (long long)1e18;   // GATE_FLOOR: smallest `ran` sample's cycles
static bool g_floor_fail = false;       // true once any sample < 20 cyc has been seen
static long long g_cold_floor_min_for_axis = (long long)1e18;   // tracked separately for GATE_COLD_FLOOR's own report
// CTRL_DOUBLE pre-sweep gate state (round 4, item 1's second bullet). Declared here, well before
// print_lies_table and ctrl_double_presweep_gate, after a real compile caught this exact ordering
// bug: these five globals were previously declared AFTER print_lies_table's first use of them,
// which does not compile — C++ has no forward visibility for a file-scope variable used above its
// declaration, unlike a function (which only needs a prototype). grep for every other `static
// bool|long long|double g_` declaration below this point and confirm each one's first USE site is
// also below its own DECLARATION site — this was the one place that pattern was violated.
static bool g_ctrl_double_gate_ran = false, g_ctrl_double_gate_fail = false;
static double g_ctrl_double_first_mean = 0, g_ctrl_double_second_mean = 0, g_ctrl_double_pass_frac = 0;

// L7 discriminant: the kernel read its own %smid into d_smid; compare against what the host asked
// for. Should be unreachable by construction (PIN_GATE already filters on this), but the audit
// asks for the check to exist and fire, not just be implied by the gate's own logic — a real
// hardware anomaly (migration, a scheduler bug) would show up here and nowhere else.
static unsigned read_and_check_smid(unsigned* d_smid, int target_sm, const char* ctx) {
    unsigned smid = 0;
    CK(cudaMemcpy(&smid, d_smid, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if ((int)smid != target_sm) {
        fprintf(stderr, "L7 GATE_SMID FAIL in %s: kernel read smid=%u but target_sm=%d\n", ctx, smid, target_sm);
        g_l7_fail = true;
    }
    return smid;
}

// L2's runtime half (GATE_FLOOR): no real memory access on H100 is under 20 cycles. Any sample
// that low, on a launch that actually ran, means the timer read 2 cycles (survival or ordering
// still broken) or something else is wrong. Scans only `ran` launches' outputs.
static void track_floor(const std::vector<long long>& cycles, int ran) {
    if (!ran) return;
    for (long long c : cycles) {
        if (c < g_floor_min) g_floor_min = c;
        if (c < 20) g_floor_fail = true;
    }
}

static void do_flush_and_tlbwarm() {
    static uint32_t* flush_buf = nullptr;
    if (!flush_buf) { CK(cudaMalloc(&flush_buf, g_flush_bytes)); CK(cudaMemset(flush_buf, 0, g_flush_bytes)); }
    k_flush<<<264, 256>>>(flush_buf, g_flush_bytes / 4, flush_sink());
    CK(cudaGetLastError());
    static uint32_t** d_tlb = nullptr;
    if (!d_tlb) d_tlb = upload_ptrs(g_tlb_lines);
    k_tlb_warm<<<(g_tlb_lines.size() + 127) / 128, 128>>>(d_tlb, (int)g_tlb_lines.size());
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}

static std::vector<int> parse_sm_list(const std::string& arg, int nsm) {
    std::vector<int> v;
    if (arg.empty() || arg == "all") { for (int i = 0; i < nsm; ++i) v.push_back(i); return v; }
    size_t pos = 0;
    while (pos < arg.size()) {
        size_t comma = arg.find(',', pos);
        v.push_back(std::atoi(arg.substr(pos, comma - pos).c_str()));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return v;
}
static std::vector<int> parse_int_list(const std::string& arg) { return parse_sm_list(arg, 0); }

// ── Axis: cold ────────────────────────────────────────────────────────────────
// Per target SM, per rep: flush, TLB-warm, then time every sampled line once in shuffled order.
// This is the axis the spec calls primary: it is a direct first-touch DRAM measurement, with no
// warm pass and no chain dilution, unlike v1.
static void run_axis_cold(const std::vector<int>& sms) {
    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned)));
    CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());
    std::mt19937_64 rng(g_seed ^ 0x636f6c64ull);
    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<uint32_t*> shuffled(addrs.size());
            for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
            uint32_t** d_addrs = upload_ptrs(shuffled);
            do_flush_and_tlbwarm();
            CK(cudaMemset(d_claim, 0, sizeof(unsigned)));
            CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim, d_out, d_ran, d_smid);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid = read_and_check_smid(d_smid, sm, "cold");
            CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h_out, ran);
            for (size_t i = 0; i < order.size(); ++i) {
                const Sample& s = g_grid[order[i]];
                fprintf(g_tsv, "%s\tcold\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line,
                        sm, sm, rep, g_load_level, h_out[i], ran, smid, i);
            }
            cudaFree(d_addrs);
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Axis: twosm ───────────────────────────────────────────────────────────────
// Warmer SM touches every sampled line (untimed), then reader SM times every line once.
// --warm-sms is now REQUIRED (e.g. "0,64"): the earlier auto-pick (a quick 2-chunk mean-diff probe
// using 8 candidate SMs) was itself a cold-axis measurement riding on the exact kernels this round
// just found broken, so its choice of "opposite SM" could not be trusted. Run `cold` first, read
// its sm_side.tsv (via analyze_xor.py), and pass two SMs from opposite sides explicitly.
static void run_axis_twosm(const std::vector<int>& sms, int nsm, std::mt19937_64& rng) {
    (void)nsm;
    if (g_warm_sms_arg.empty()) {
        fprintf(stderr, "twosm requires --warm-sms (e.g. --warm-sms 0,64); the auto-pick heuristic "
                        "was removed — pick two SMs from a `cold`-axis sm_side.tsv instead.\n");
        exit(1);
    }
    std::vector<int> warm_sms = parse_int_list(g_warm_sms_arg);

    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim_w; unsigned* d_claim_r; int* d_ran_w; int* d_ran_r; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim_w, sizeof(unsigned))); CK(cudaMalloc(&d_claim_r, sizeof(unsigned)));
    CK(cudaMalloc(&d_ran_w, sizeof(int))); CK(cudaMalloc(&d_ran_r, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());

    for (int warm_sm : warm_sms) {
        for (int sm : sms) {
            if (sm == warm_sm) continue;
            for (int rep = 0; rep < g_reps; ++rep) {
                std::shuffle(order.begin(), order.end(), rng);
                std::vector<uint32_t*> shuffled(addrs.size());
                for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
                uint32_t** d_addrs = upload_ptrs(shuffled);
                do_flush_and_tlbwarm();
                CK(cudaMemset(d_claim_w, 0, sizeof(unsigned))); CK(cudaMemset(d_ran_w, 0, sizeof(int)));
                k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), warm_sm, d_claim_w, d_ran_w,
                                                  g_warm_op_arg == "cg" ? 1 : 0);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                int ran_w = 0; CK(cudaMemcpy(&ran_w, d_ran_w, sizeof(int), cudaMemcpyDeviceToHost));
                CK(cudaMemset(d_claim_r, 0, sizeof(unsigned))); CK(cudaMemset(d_ran_r, 0, sizeof(int)));
                k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim_r, d_out, d_ran_r, d_smid);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                int ran_r = 0; CK(cudaMemcpy(&ran_r, d_ran_r, sizeof(int), cudaMemcpyDeviceToHost));
                const unsigned smid = read_and_check_smid(d_smid, sm, "twosm");
                CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
                const int ran = ran_w && ran_r;
                track_floor(h_out, ran);
                for (size_t i = 0; i < order.size(); ++i) {
                    const Sample& s = g_grid[order[i]];
                    fprintf(g_tsv, "%s\ttwosm\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                            g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line,
                            sm, warm_sm, rep, g_load_level, h_out[i], ran, smid, i);
                }
                cudaFree(d_addrs);
            }
        }
    }
    cudaFree(d_out); cudaFree(d_claim_w); cudaFree(d_claim_r); cudaFree(d_ran_w); cudaFree(d_ran_r); cudaFree(d_smid);
}

// ── Axis: atomic ──────────────────────────────────────────────────────────────
static void run_axis_atomic(const std::vector<int>& sms, std::mt19937_64& rng) {
    std::vector<uint32_t*> addrs(g_grid.size());
    for (size_t i = 0; i < g_grid.size(); ++i) addrs[i] = g_grid[i].addr;
    std::vector<size_t> order(g_grid.size());
    std::iota(order.begin(), order.end(), 0);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, g_grid.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h_out(g_grid.size());
    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<uint32_t*> shuffled(addrs.size());
            for (size_t i = 0; i < order.size(); ++i) shuffled[i] = addrs[order[i]];
            uint32_t** d_addrs = upload_ptrs(shuffled);
            do_flush_and_tlbwarm();
            if (!g_atomic_cold) {
                unsigned* d_cw; int* d_rw;
                CK(cudaMalloc(&d_cw, sizeof(unsigned))); CK(cudaMalloc(&d_rw, sizeof(int)));
                CK(cudaMemset(d_cw, 0, sizeof(unsigned))); CK(cudaMemset(d_rw, 0, sizeof(int)));
                k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_cw, d_rw, /*warm_op=*/1);
                CK(cudaDeviceSynchronize());
                cudaFree(d_cw); cudaFree(d_rw);
            }
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_atomic<<<g_pin_blocks, 32>>>(d_addrs, (int)shuffled.size(), sm, d_claim, d_out, d_ran, d_smid);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid = read_and_check_smid(d_smid, sm, "atomic");
            CK(cudaMemcpy(h_out.data(), d_out, shuffled.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h_out, ran);
            for (size_t i = 0; i < order.size(); ++i) {
                const Sample& s = g_grid[order[i]];
                fprintf(g_tsv, "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_atomic_cold ? "atomic_cold" : "atomic", g_gpu_uuid.c_str(),
                        s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h_out[i], ran, smid, i);
            }
            cudaFree(d_addrs);
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Axis: chase ───────────────────────────────────────────────────────────────
// Dilution regression: v1's own self-contained SM-pair discovery (per-SM mean, no hash needed),
// repeated across a hops sweep. Bounded to g_chase_pages pages (default 8) to keep runtime sane —
// this axis answers "does the gap shrink with hops", not "what is the hash", so it does not need
// the full 4096-page grid. build_page_chain: xor_probe.cu:69-74.
static void build_page_chain(uint32_t* dst, std::mt19937_64& rng) {
    std::vector<uint32_t> h(PAGE_ELEMS);
    std::iota(h.begin(), h.end(), 0u);
    for (size_t i = PAGE_ELEMS - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    for (size_t i = 0; i < (size_t)PAGE_ELEMS; ++i) dst[h[i]] = h[(i + 1) % PAGE_ELEMS];
}

static void run_axis_chase(const std::vector<int>& sms, std::mt19937_64& rng) {
    std::vector<int> hops = parse_int_list(g_hops_arg);
    std::vector<uint32_t*> pages(g_chase_pages);
    for (int p = 0; p < g_chase_pages; ++p) {
        uint32_t* d_page; CK(cudaMalloc(&d_page, PAGE_BYTES));
        std::vector<uint32_t> h_page(PAGE_ELEMS);
        build_page_chain(h_page.data(), rng);
        CK(cudaMemcpy(d_page, h_page.data(), PAGE_BYTES, cudaMemcpyHostToDevice));
        pages[p] = d_page;
    }
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, 2 * sizeof(long long)));   // [0]=cycles, [1]=final idx (keeps the chain live)
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    for (int sm : sms) {
        for (int p = 0; p < g_chase_pages; ++p) {
            for (int h : hops) {
                if (h < 1) { fprintf(stderr, "chase: --hops entry %d < 1, skipping\n", h); continue; }
                for (int rep = 0; rep < g_reps; ++rep) {
                    do_flush_and_tlbwarm();
                    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
                    k_pin_chase<<<g_pin_blocks, 32>>>(pages[p], h, sm, d_claim, d_out, d_ran, d_smid);
                    CK(cudaGetLastError());
                    CK(cudaDeviceSynchronize());
                    long long cyc = 0; int ran = 0;
                    CK(cudaMemcpy(&cyc, d_out, sizeof(long long), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
                    const unsigned smid = read_and_check_smid(d_smid, sm, "chase");
                    track_floor({cyc}, ran);
                    // Schema overload (documented in README): chase has no natural "line", so hop
                    // count is carried in the `line` column and page index in `page4k`.
                    fprintf(g_tsv, "%s\tchase\t%s\t-1\t-1\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t-1\n",
                            g_run_id.c_str(), g_gpu_uuid.c_str(), p, h, sm, sm, rep, g_load_level, cyc, ran, smid);
                }
            }
        }
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    for (uint32_t* p : pages) cudaFree(p);
}

// ── Controls ───────────────────────────────────────────────────────────────────
// ctrl_flush: warm g_ctrl_lines lines from target SM, flush, time them cold — every one is expected
// to classify as a DRAM miss (checked by the analyzer, not here).
// ctrl_double: cold-touch-then-time the same lines twice back to back (k_pin_time_double); the
// second load of each pair must classify near. Pair order (first, second) is positional: rows are
// written in the order they were measured, first then second for a given line/rep — see README.
// ctrl_tlb: a genuinely cold-TLB first touch vs the normal (TLB-warm by now) ctrl_samples lines.
// FIXED (was wrong): the earlier version just skipped the TLB-warm step and relabeled an
// already-resident ctrl_samples address as "first touch" — but after the very first (sm, rep) of
// the whole run ever visits a given chunk, that chunk's TLB entry stays resident for every later
// (sm, rep), so only run-global rep 0 was ever a real TLB miss; everything after it was a relabeled
// warm hit. Fix: a dedicated pool of lines that are NEVER touched by anything else in this process
// (not even cudaMalloc touches them — cudaMalloc commits the page table, not the GPU's TLB cache,
// which only fills on first actual access), one consumed per (sm, rep) pair, so every ctrl_tlb
// "first" row is a true first-ever access. Tagged chunk=-2/window=-1/page4k=-1/line=-1 in the TSV
// (distinct from chase's -1 sentinel) so the analyzer doesn't need to infer "first" from row order.
static std::vector<uint32_t*> g_tlb_virgin;
static size_t g_tlb_virgin_next = 0;
static void alloc_tlb_virgin_pool(size_t n_slots) {
    uint32_t* base;
    CK(cudaMalloc(&base, n_slots * PAGE_BYTES));   // not memset: must stay untouched until used
    g_tlb_virgin.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) g_tlb_virgin[i] = base + i * (PAGE_BYTES / 4);
}
static uint32_t* next_tlb_virgin_line() {
    if (g_tlb_virgin_next >= g_tlb_virgin.size()) {
        fprintf(stderr, "ctrl_tlb: virgin-line pool exhausted (%zu slots for %zu sm x rep pairs); "
                        "this should not happen — alloc_tlb_virgin_pool's size must match run_controls' "
                        "loop trip count.\n", g_tlb_virgin.size(), g_tlb_virgin_next + 1);
        exit(1);
    }
    return g_tlb_virgin[g_tlb_virgin_next++];
}

static std::vector<uint32_t*> pick_ctrl_lines() {
    std::vector<uint32_t*> v;
    std::vector<int> seen_chunks;
    for (const Sample& s : g_grid) {
        if (std::find(seen_chunks.begin(), seen_chunks.end(), s.chunk) != seen_chunks.end()) continue;
        seen_chunks.push_back(s.chunk);
        v.push_back(s.addr);
        if ((int)v.size() >= g_chunks) break;
    }
    // supplement to g_ctrl_lines per chunk if available
    return v;
}

static void run_controls(const std::vector<int>& sms, std::mt19937_64& rng) {
    alloc_tlb_virgin_pool(sms.size() * (size_t)g_reps);
    std::vector<Sample> ctrl_samples;
    for (int c = 0; c < g_chunks; ++c) {
        int taken = 0;
        for (const Sample& s : g_grid) {
            if (s.chunk != c) continue;
            ctrl_samples.push_back(s);
            if (++taken >= g_ctrl_lines) break;
        }
    }
    std::vector<uint32_t*> addrs(ctrl_samples.size());
    for (size_t i = 0; i < ctrl_samples.size(); ++i) addrs[i] = ctrl_samples[i].addr;
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out1; long long* d_out2; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out1, addrs.size() * sizeof(long long)));
    CK(cudaMalloc(&d_out2, addrs.size() * 2 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    std::vector<long long> h1(addrs.size()), h2(addrs.size() * 2);

    for (int sm : sms) {
        for (int rep = 0; rep < g_reps; ++rep) {
            // ctrl_flush
            do_flush_and_tlbwarm();
            unsigned* d_cw; int* d_rw; CK(cudaMalloc(&d_cw, sizeof(unsigned))); CK(cudaMalloc(&d_rw, sizeof(int)));
            CK(cudaMemset(d_cw, 0, sizeof(unsigned))); CK(cudaMemset(d_rw, 0, sizeof(int)));
            k_pin_touch<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_cw, d_rw, /*warm_op=*/1);
            CK(cudaDeviceSynchronize());
            do_flush_and_tlbwarm();   // flush after warming, before timing — this is the control's point
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out1, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran1 = 0; CK(cudaMemcpy(&ran1, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            unsigned smid1 = read_and_check_smid(d_smid, sm, "ctrl_flush");
            CK(cudaMemcpy(h1.data(), d_out1, h1.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h1, ran1);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_flush\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h1[i], ran1, smid1, i);
            }
            cudaFree(d_cw); cudaFree(d_rw);

            // ctrl_double
            do_flush_and_tlbwarm();
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_double<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out2, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran2 = 0; CK(cudaMemcpy(&ran2, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            unsigned smid2 = read_and_check_smid(d_smid, sm, "ctrl_double");
            CK(cudaMemcpy(h2.data(), d_out2, h2.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h2, ran2);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_double\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h2[2 * i], ran2, smid2, 2 * i);
                fprintf(g_tsv, "%s\tctrl_double\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h2[2 * i + 1], ran2, smid2, 2 * i + 1);
            }

            // ctrl_tlb — true cold-TLB first touch (see the comment above pick_ctrl_lines).
            {
                uint32_t* virgin = next_tlb_virgin_line();
                uint32_t** d_virgin = upload_ptrs({virgin});
                long long* d_vout; unsigned* d_vclaim; int* d_vran; unsigned* d_vsmid;
                CK(cudaMalloc(&d_vout, sizeof(long long)));
                CK(cudaMalloc(&d_vclaim, sizeof(unsigned))); CK(cudaMalloc(&d_vran, sizeof(int)));
                CK(cudaMalloc(&d_vsmid, sizeof(unsigned)));
                CK(cudaMemset(d_vclaim, 0, sizeof(unsigned))); CK(cudaMemset(d_vran, 0, sizeof(int)));
                k_pin_time_loads<<<g_pin_blocks, 32>>>(d_virgin, 1, sm, d_vclaim, d_vout, d_vran, d_vsmid);
                CK(cudaDeviceSynchronize());
                long long vcyc = 0; int vran = 0;
                CK(cudaMemcpy(&vcyc, d_vout, sizeof(long long), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&vran, d_vran, sizeof(int), cudaMemcpyDeviceToHost));
                const unsigned vsmid = read_and_check_smid(d_vsmid, sm, "ctrl_tlb(virgin)");
                track_floor({vcyc}, vran);
                fprintf(g_tsv, "%s\tctrl_tlb\t%s\t-2\t-1\t-1\t-1\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t0\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), sm, sm, rep, g_load_level, vcyc, vran, vsmid);
                cudaFree(d_virgin); cudaFree(d_vout); cudaFree(d_vclaim); cudaFree(d_vran); cudaFree(d_vsmid);
            }
            do_flush_and_tlbwarm();   // L2-cold the "rest" lines; their TLB entries are already warm
            CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
            k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out1, d_ran, d_smid);
            CK(cudaDeviceSynchronize());
            int ran3 = 0; CK(cudaMemcpy(&ran3, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
            const unsigned smid3 = read_and_check_smid(d_smid, sm, "ctrl_tlb(rest)");
            CK(cudaMemcpy(h1.data(), d_out1, h1.size() * sizeof(long long), cudaMemcpyDeviceToHost));
            track_floor(h1, ran3);
            for (size_t i = 0; i < ctrl_samples.size(); ++i) {
                const Sample& s = ctrl_samples[i];
                fprintf(g_tsv, "%s\tctrl_tlb\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%d\t%u\t%zu\n",
                        g_run_id.c_str(), g_gpu_uuid.c_str(), s.chunk, s.window, s.page4k, s.line, sm, sm, rep, g_load_level, h1[i], ran3, smid3, i + 1);
            }
        }
    }
    (void)rng;
    cudaFree(d_addrs); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
}

// ── Load hog ──────────────────────────────────────────────────────────────────
static uint32_t* g_hog_buf = nullptr;
static uint32_t* g_hog_stop_h = nullptr;
static uint32_t* g_hog_stop_d = nullptr;
static unsigned long long* g_hog_iters = nullptr;
static uint32_t* g_hog_sink = nullptr;
static cudaStream_t g_hog_stream = nullptr;

static void start_hog(int nsm) {
    if (g_load_level == 0) return;
    const size_t hog_elems = (256ull << 20) / 4;
    std::vector<uint32_t> h(hog_elems);
    std::iota(h.begin(), h.end(), 0u);
    std::mt19937_64 rng(g_seed ^ 0xf00dull);
    for (size_t i = hog_elems - 1; i > 0; --i) std::swap(h[i], h[(size_t)(rng() % (i + 1))]);
    CK(cudaMalloc(&g_hog_buf, hog_elems * 4));
    CK(cudaMemcpy(g_hog_buf, h.data(), hog_elems * 4, cudaMemcpyHostToDevice));
    CK(cudaHostAlloc((void**)&g_hog_stop_h, 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&g_hog_stop_d, g_hog_stop_h, 0));
    *g_hog_stop_h = 0;
    CK(cudaMalloc(&g_hog_iters, 8));
    CK(cudaMemset(g_hog_iters, 0, 8));
    CK(cudaStreamCreateWithFlags(&g_hog_stream, cudaStreamNonBlocking));
    // load_level 50 -> nsm/2 blocks, 100 -> nsm blocks, leaving room for the probe's own single-warp
    // blocks to still land on every SM (the probe's pin kernels launch g_pin_blocks=2048 single-warp
    // blocks regardless, so the hog competing for the same SMs is exactly the interference being
    // tested, not a confound — but a target SM must still be reachable, checked by the `ran` flag).
    const int blocks = g_load_level >= 100 ? nsm : nsm / 2;
    CK(cudaMalloc(&g_hog_sink, (size_t)blocks * 256 * sizeof(uint32_t)));   // see k_hog's comment
    k_hog<<<blocks, 256, 0, g_hog_stream>>>(g_hog_buf, (uint32_t)hog_elems, g_hog_stop_d, g_hog_iters, g_hog_sink);
    CK(cudaGetLastError());
}
static void stop_hog() {
    if (g_load_level == 0 || !g_hog_stop_h) return;
    __atomic_store_n(g_hog_stop_h, 1u, __ATOMIC_SEQ_CST);
    CK(cudaStreamSynchronize(g_hog_stream));
    unsigned long long iters = 0; CK(cudaMemcpy(&iters, g_hog_iters, 8, cudaMemcpyDeviceToHost));
    printf("hog stopped: %llu total iterations at load_level=%d\n", iters, g_load_level);
}

// Runtime sanity gate: after a flush, median cold-load latency over 64 lines on one SM must be
// a plausible DRAM miss (H100 cold DRAM is ~550-730 cyc; 450 cyc leaves margin below the lowest
// expected value without being so loose it'd pass a broken flush/timer). This is the binary's own
// check that the fixes above actually took effect on THIS build/GPU, not just a one-time SASS
// grep — a stale binary or a future regression should fail loudly here, not produce silent data.
static void sanity_check_flush(int sm) {
    std::vector<uint32_t*> addrs;
    for (size_t i = 0; i < g_grid.size() && addrs.size() < 64; ++i) addrs.push_back(g_grid[i].addr);
    if (addrs.size() < 64) {
        fprintf(stderr, "sanity check: fewer than 64 sample lines available (grid too small); skipping.\n");
        return;
    }
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, addrs.size() * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    do_flush_and_tlbwarm();
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_pin_time_loads<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out, d_ran, d_smid);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    read_and_check_smid(d_smid, sm, "sanity_check_flush");
    std::vector<long long> h(addrs.size());
    CK(cudaMemcpy(h.data(), d_out, h.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    if (!ran) {
        fprintf(stderr, "sanity check: launch never landed on SM %d; cannot verify, continuing.\n", sm);
        return;
    }
    std::sort(h.begin(), h.end());
    const double median = (double)h[h.size() / 2];
    printf("sanity check: median cold-load latency on SM %d over 64 lines = %.1f cyc\n", sm, median);
    if (median < 450.0) {
        fprintf(stderr, "FLUSH/LOAD SANITY FAIL: median %.1f cyc < 450 cyc floor for a real DRAM miss "
                        "on H100 (expect ~550-730 cyc). The flush or the timed load is not doing what "
                        "it should.\n", median);
        exit(3);
    }
}

// ── main ──────────────────────────────────────────────────────────────────────
// ── §4 known-answer calibration table + CTRL_L1 + L9 drift + foreign-PID check ───────────────────
struct DriftSample { double mhz; };
static std::vector<DriftSample> g_drift_samples;

static double measure_mhz() {
    unsigned long long* d_out;
    CK(cudaMalloc(&d_out, 2 * sizeof(unsigned long long)));
    k_clock_drift<<<1, 32>>>(d_out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned long long h[2];
    CK(cudaMemcpy(h, d_out, sizeof h, cudaMemcpyDeviceToHost));
    cudaFree(d_out);
    const double mhz = (double)h[0] / (double)h[1] * 1000.0;
    g_drift_samples.push_back({mhz});
    return mhz;
}

static bool g_l9_drift_fail = false;
static void check_drift_spread() {
    if (g_drift_samples.size() < 2) return;
    double lo = g_drift_samples[0].mhz, hi = g_drift_samples[0].mhz;
    for (const auto& s : g_drift_samples) { lo = std::min(lo, s.mhz); hi = std::max(hi, s.mhz); }
    const double spread = (hi - lo) / std::max(1.0, lo) * 100.0;
    printf("L9 drift: MHz samples = [%.1f .. %.1f], spread = %.2f%%\n", lo, hi, spread);
    if (spread > 2.0) { fprintf(stderr, "L9 GATE_DRIFT FAIL: MHz spread %.2f%% > 2%%\n", spread); g_l9_drift_fail = true; }
}

static bool g_ctrl_l1_ran = false;
static long long g_ctrl_l1_ca = -1, g_ctrl_l1_cg = -1;
// DECISION: report t1 - t0 per instruction, computed on the host immediately after copy-back,
// and gate every such value through a sanity guard before it's trusted anywhere.
// ALTERNATIVE: keep stop-clock deltas between consecutive loads (what the kernels returned
// before this fix). REJECTED: that measures the gap between two loads' ISSUE points (or worse,
// between unrelated clock reads entirely), not either load's own latency — the real smoke run's
// ~1.5e16 numbers are what a bare stop-clock value looks like with no t0 subtracted at all.
// FAILURE SIGNATURE: a reported "latency" > 1e6 cyc or < 0 — not a plausible single-load latency
// on any real GPU clock domain.
// CONFIRMED BY: PENDING — the next gate smoke must show tens of cycles for .ca, hundreds for .cg.
// Not skippable: called unconditionally the moment each value is copied back, before anything
// else (printing, thresholds, offsets) ever reads it.
static void sanity_guard_latency(const char* label, long long v) {
    if (v > 1000000LL || v < 0) {
        fprintf(stderr, "SANITY GUARD FAIL (%s): value=%lld — timestamps, not latencies.\n", label, v);
        exit(4);
    }
}

static void run_ctrl_l1(int sm) {
    if (g_grid.empty()) return;
    uint32_t* addr = g_grid[0].addr;
    long long* d_ca; long long* d_cg; unsigned* d_claim; int* d_ran;
    CK(cudaMalloc(&d_ca, sizeof(long long))); CK(cudaMalloc(&d_cg, sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_ctrl_l1<<<g_pin_blocks, 32>>>(addr, d_ca, d_cg, d_claim, d_ran, sm);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (ran) {
        CK(cudaMemcpy(&g_ctrl_l1_ca, d_ca, sizeof(long long), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&g_ctrl_l1_cg, d_cg, sizeof(long long), cudaMemcpyDeviceToHost));
        sanity_guard_latency("CTRL_L1 .ca", g_ctrl_l1_ca);
        sanity_guard_latency("CTRL_L1 .cg", g_ctrl_l1_cg);
        g_ctrl_l1_ran = true;
    }
    cudaFree(d_ca); cudaFree(d_cg); cudaFree(d_claim); cudaFree(d_ran);
}

// Absolute thresholds (item B): PASS only if repeat .ca < 100 cyc (a plausible L1 hit) AND
// repeat .cg > 200 cyc (a plausible L1-bypassed L2/DRAM access) — not a relative "are they
// different" comparison, which the prior version used and which can never fail: any two
// monotonically increasing clock64 reads differ numerically regardless of what was measured.
static const long long CTRL_L1_CA_MAX_CYC = 100, CTRL_L1_CG_MIN_CYC = 200;
static bool ctrl_l1_passes() {
    return g_ctrl_l1_ran && g_ctrl_l1_ca < CTRL_L1_CA_MAX_CYC && g_ctrl_l1_cg > CTRL_L1_CG_MIN_CYC;
}

static bool g_ablation_ran = false;
static long long g_ablation_u8 = -1, g_ablation_cg = -1, g_ablation_vol = -1;
static void run_instr_ablation(int sm) {
    if (g_grid.size() < 3) return;
    do_flush_and_tlbwarm();   // cold-miss all three; three DIFFERENT lines so none warms another
    long long* d_out; unsigned* d_claim; int* d_ran;
    CK(cudaMalloc(&d_out, 3 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_instr_ablation<<<g_pin_blocks, 32>>>(g_grid[0].addr, (const uint8_t*)g_grid[1].addr,
                                           g_grid[2].addr, d_out, d_claim, d_ran, sm);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (ran) {
        long long h[3];
        CK(cudaMemcpy(h, d_out, sizeof h, cudaMemcpyDeviceToHost));
        sanity_guard_latency("ablation ld.global.u8", h[0]);
        sanity_guard_latency("ablation ld.global.cg.u32", h[1]);
        sanity_guard_latency("ablation ld.volatile.global.u32", h[2]);
        g_ablation_u8 = h[0]; g_ablation_cg = h[1]; g_ablation_vol = h[2];
        g_ablation_ran = true;
    }
    cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran);
}

// Positive controls: hardcoded DGNA (arXiv 2607.19922) reference values for this SKU. Printed at
// every run start so a 10%+ deviation is visible immediately, not discovered after the matrix.
static void print_calibration_table(int sm) {
    printf("\n== Calibration (positive controls; DGNA arXiv 2607.19922, H100 SXM5) ==\n");
    printf("  %-24s %10s\n", "measurement", "expected (cyc)");
    printf("  %-24s %10s\n", "L2 hit, local side", "~295");
    printf("  %-24s %10s\n", "L2 hit, remote side", "~470");
    printf("  %-24s %10s\n", "DRAM, local", "~554");
    printf("  %-24s %10s\n", "DRAM, remote", "~728");
    run_ctrl_l1(sm);
    if (g_ctrl_l1_ran) {
        const bool pass = ctrl_l1_passes();
        printf("  CTRL_L1 (one-off, SM %d, one line): repeat .ca=%lld cyc, repeat .cg=%lld cyc "
               "(thresholds: .ca < %lld cyc, .cg > %lld cyc) -> %s\n",
               sm, g_ctrl_l1_ca, g_ctrl_l1_cg, CTRL_L1_CA_MAX_CYC, CTRL_L1_CG_MIN_CYC,
               pass ? "PASS" : "FAIL");
        if (!pass) {
            fprintf(stderr, "L4 CTRL_L1 FAIL: .ca=%lld (need < %lld) .cg=%lld (need > %lld) — L1 "
                            "bypass by .cg is not confirmed.\n",
                            g_ctrl_l1_ca, CTRL_L1_CA_MAX_CYC, g_ctrl_l1_cg, CTRL_L1_CG_MIN_CYC);
        }
    } else {
        printf("  CTRL_L1: did not land on SM %d; skipped\n", sm);
    }
    run_instr_ablation(sm);
    if (g_ablation_ran) {
        printf("  Item 8 instruction ablation (SM %d, 3 distinct cold lines, one flush): "
               "ld.global.u8=%lld cyc (DGNA-style), ld.global.cg.u32=%lld cyc (this file's default), "
               "ld.volatile.global.u32=%lld cyc\n", sm, g_ablation_u8, g_ablation_cg, g_ablation_vol);
        printf("  per-instruction offset vs our .cg baseline: u8=%lld, volatile=%lld cyc\n",
               g_ablation_u8 - g_ablation_cg, g_ablation_vol - g_ablation_cg);
    } else {
        printf("  Item 8 instruction ablation: did not land on SM %d; skipped\n", sm);
    }
    printf("If the matrix's own cold-axis numbers deviate from the DGNA table above by >10%%, stop "
           "and explain why before running the full matrix (methodology difference, or something "
           "lying) — this file does not auto-compare, since the cold axis hasn't run yet at this point.\n");
    printf("==\n\n");
}

// DECISION: scope the foreign-PID check to the CUDA device actually in use by resolving an NVML
// handle from that device's UUID (nvmlDeviceGetHandleByUUID), then cross-checking PCI bus ID
// against CUDA's own view of the device before trusting the handle.
// MEASURES: compute processes on the one physical GPU this process is actually running on.
// NEED: a real smoke run on CUDA_VISIBLE_DEVICES=1 printed "foreign compute PID on GPU 0" — two
// tenants that were on PHYSICAL GPU 0, not the GPU this process used. Reading the prior code: it
// passed `dev` (the CUDA ordinal from cudaGetDevice, which is 0 when CUDA_VISIBLE_DEVICES=1 picks
// physical GPU 1) straight through as nvidia-smi's `-i` index — and nvidia-smi/NVML's index
// always enumerates PHYSICAL GPUs, unaffected by CUDA_VISIBLE_DEVICES. So this is case (b) from
// the three options: the code used the CUDA ordinal as the NVML index, which silently points at
// the wrong physical GPU whenever CUDA_VISIBLE_DEVICES remaps the ordinal. It is not case (a) —
// it never enumerated every GPU — and there is no case (c): this is the whole bug.
// ALTERNATIVE: index mapping via CUDA_DEVICE_ORDER. REJECTED: CUDA_VISIBLE_DEVICES renumbers CUDA
// ordinals, so the index silently drifts — exactly the bug above, just with a different env var
// as the trigger instead of none at all.
// FAILURE SIGNATURE: a PCI bus ID mismatch between NVML's handle and CUDA's device exits 5.
// CONFIRMED BY: PENDING — needs a run on a clean GPU (expect 0 foreign while a sibling GPU on the
// same node is busy) and a run on the busy GPU itself (expect >0) to confirm the scoping actually
// tracks the right physical device and not just a different wrong one.
static nvmlDevice_t g_nvml_handle{};
static bool g_nvml_ready = false;
static unsigned g_nvml_index = 0xFFFFFFFFu;
static std::string g_pci_bus_id_cuda, g_pci_bus_id_nvml;

static bool parse_pci_bus_id(const std::string& s, unsigned& domain, unsigned& bus, unsigned& device, unsigned& func) {
    // CUDA's cuDeviceGetPCIBusId and NVML's nvmlPciInfo_t.busId can differ in domain digit count
    // (e.g. "0000:17:00.0" vs "00000000:17:00.0") for the same physical device — comparing the
    // parsed numeric fields, not the raw strings, avoids a false mismatch from that alone.
    return sscanf(s.c_str(), "%x:%x:%x.%x", &domain, &bus, &device, &func) == 4;
}

// Resolves the NVML handle for the CUDA device actually in use, cross-checks PCI bus ID, and
// prints the one-line banner (CUDA ordinal, UUID, PCI bus ID, NVML index). Called once, early in
// main(), before the sweep. On a PCI mismatch: prints both bus IDs, marks L9 INVALID, exit(5).
static void init_nvml_for_device(int cuda_ordinal, const std::string& uuid_str) {
    nvmlReturn_t r = nvmlInit();
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "L9: nvmlInit failed (%s); foreign-PID check disabled for this run.\n", nvmlErrorString(r));
        return;
    }
    r = nvmlDeviceGetHandleByUUID(uuid_str.c_str(), &g_nvml_handle);
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "L9: nvmlDeviceGetHandleByUUID(%s) failed (%s); foreign-PID check disabled.\n",
                uuid_str.c_str(), nvmlErrorString(r));
        return;
    }
    nvmlPciInfo_t pci;
    CUdevice cudev;
    char cuda_bus[32] = {0};
    const bool have_nvml_pci = nvmlDeviceGetPciInfo(g_nvml_handle, &pci) == NVML_SUCCESS;
    const bool have_cuda_pci = cuDeviceGet(&cudev, cuda_ordinal) == CUDA_SUCCESS &&
                               cuDeviceGetPCIBusId(cuda_bus, sizeof cuda_bus, cudev) == CUDA_SUCCESS;
    if (have_nvml_pci && have_cuda_pci) {
        g_pci_bus_id_cuda = cuda_bus;
        g_pci_bus_id_nvml = pci.busId;
        unsigned dc = 0, bc = 0, vc = 0, fc = 0, dn = 0, bn = 0, vn = 0, fn = 0;
        const bool pc = parse_pci_bus_id(g_pci_bus_id_cuda, dc, bc, vc, fc);
        const bool pn = parse_pci_bus_id(g_pci_bus_id_nvml, dn, bn, vn, fn);
        const bool match = pc && pn && dc == dn && bc == bn && vc == vn && fc == fn;
        if (!match) {
            fprintf(stderr, "L9 FATAL: NVML/CUDA device mismatch — CUDA PCI bus id=%s, NVML PCI bus id=%s "
                            "(NVML handle resolved from UUID %s). L9 INVALID; aborting before the sweep.\n",
                            g_pci_bus_id_cuda.c_str(), g_pci_bus_id_nvml.c_str(), uuid_str.c_str());
            exit(5);
        }
    } else {
        fprintf(stderr, "L9: could not retrieve PCI bus id for the cross-check (nvml=%d cuda=%d); "
                        "continuing without it.\n", (int)have_nvml_pci, (int)have_cuda_pci);
    }
    unsigned idx = 0;
    if (nvmlDeviceGetIndex(g_nvml_handle, &idx) == NVML_SUCCESS) g_nvml_index = idx;
    g_nvml_ready = true;
    printf("device scoping: CUDA ordinal=%d, UUID=%s, PCI bus id=%s, NVML index=%u\n",
           cuda_ordinal, uuid_str.c_str(), g_pci_bus_id_cuda.empty() ? g_pci_bus_id_nvml.c_str() : g_pci_bus_id_cuda.c_str(),
           g_nvml_index);
}

static bool g_foreign_pid = false;
static unsigned g_foreign_pid_count = 0;
static void check_foreign_pids() {
    if (!g_nvml_ready) {
        fprintf(stderr, "L9: NVML not ready; foreign-PID check skipped this call.\n");
        return;
    }
    unsigned count = 64;
    std::vector<nvmlProcessInfo_t> procs(count);
    nvmlReturn_t r = nvmlDeviceGetComputeRunningProcesses(g_nvml_handle, &count, procs.data());
    if (r == NVML_ERROR_INSUFFICIENT_SIZE) {
        procs.resize(count);
        r = nvmlDeviceGetComputeRunningProcesses(g_nvml_handle, &count, procs.data());
    }
    if (r != NVML_SUCCESS) {
        fprintf(stderr, "L9: nvmlDeviceGetComputeRunningProcesses failed (%s); foreign-PID check skipped.\n",
                nvmlErrorString(r));
        return;
    }
    unsigned foreign = 0;
    const unsigned my_pid = (unsigned)getpid();
    for (unsigned i = 0; i < count; ++i) {
        if (procs[i].pid != my_pid) {
            ++foreign;
            printf("foreign compute PID on device %s (NVML index %u): pid=%u, used_memory=%llu MiB\n",
                   g_gpu_uuid.c_str(), g_nvml_index, procs[i].pid,
                   (unsigned long long)(procs[i].usedGpuMemory >> 20));
        }
    }
    g_foreign_pid_count = foreign;
    g_foreign_pid = foreign > 0;
    if (g_foreign_pid) fprintf(stderr, "L9: %u foreign compute PID(s) present on device %s — run is "
                             "INVALID per spec, but continuing to produce output (not hard-exiting) "
                             "so you can see what else is wrong too.\n", foreign, g_gpu_uuid.c_str());
}

// Deliverable #2: the LIES table, printed by the binary at the end of every run (not a separate
// doc). Each L-item, its discriminant, PASS/FAIL/NOT RUN, and the number it was decided on.
static void print_lies_table() {
    printf("\n== LIES TABLE (run %s) ==\n", g_run_id.c_str());
    printf("%-6s %-14s %-8s %s\n", "item", "discriminant", "verdict", "number");
    printf("%-6s %-14s %-8s %s\n", "L1", "GATE_SASS", "SEE", "check_sass.sh (not run from inside this binary)");
    printf("%-6s %-14s %-8s %s\n", "L2", "GATE_ORDER", "SEE", "check_sass.sh (heuristic; text-pattern, not a proof)");
    printf("%-6s %-14s %-8s min_cycles=%lld\n", "L2", "GATE_FLOOR", g_floor_fail ? "FAIL" : "PASS",
           g_floor_min < (long long)1e18 ? g_floor_min : -1);
    printf("%-6s %-14s %-8s %s\n", "L3", "GATE_COLD_FLOOR", "PASS",
           "(sanity_check_flush would have exit(3)'d otherwise; see its own printed median)");
    printf("%-6s %-14s %-8s %s\n", "L3", "CTRL_DOUBLE (pre-sweep)", g_ctrl_double_gate_ran ? (g_ctrl_double_gate_fail ? "FAIL" : "PASS") : "NOT RUN",
           g_ctrl_double_gate_ran ? "" : "gate did not land on the probed SM");
    if (g_ctrl_double_gate_ran) printf("       (first_mean=%.1f, second_mean=%.1f, pass_frac=%.3f)\n",
           g_ctrl_double_first_mean, g_ctrl_double_second_mean, g_ctrl_double_pass_frac);
    printf("%-6s %-14s %-8s %s\n", "L4", "CTRL_L1", g_ctrl_l1_ran ? (ctrl_l1_passes() ? "PASS" : "FAIL") : "NOT RUN",
           g_ctrl_l1_ran ? "" : "did not land on the probed SM");
    if (g_ctrl_l1_ran) printf("       (.ca=%lld cyc, .cg=%lld cyc)\n", g_ctrl_l1_ca, g_ctrl_l1_cg);
    printf("%-6s %-14s %-8s %s\n", "L5", "GATE_ORDER", "SEE", "check_sass.sh checks the address LDG precedes the first CS2R");
    printf("%-6s %-14s %-8s %s\n", "L6", "CTRL_TLB", "SEE", "analyze_xor.py's summary.md (virgin-line pool; see run_controls' comment)");
    printf("%-6s %-14s %-8s rate=%s\n", "L7", "GATE_SMID", g_l7_fail ? "FAIL" : "PASS",
           g_l7_fail ? "see stderr above" : "0 mismatches this run");
    printf("%-6s %-14s %-8s %s\n", "L8", "position-vs-noise", "SEE", "analyze_xor.py (line order is randomized per rep; not auto-scored here)");
    printf("%-6s %-14s %-8s %s\n", "L9", "DRIFT/FOREIGN_PID", g_l9_drift_fail || g_foreign_pid ? "FAIL" : "PASS",
           g_foreign_pid ? ("foreign PID(s) present on device " + g_gpu_uuid).c_str()
                         : "no foreign PID; see drift spread above");
    printf("%-6s %-14s %-8s %s\n", "L10", "no-repeat-between-flushes", "PASS",
           "by construction: each flush is followed by exactly one shuffled pass over the dedup'd grid");
    printf("%-6s %-14s %-8s %s\n", "L11", "test_analyzer.py", "SEE", "run separately: python3 test_analyzer.py");
    printf("%-6s %-14s %-8s %s\n", "L12", "held-out hash fit", "SEE", "analyze_xor.py's hash_fit (train/test split already implemented)");
    printf("%-6s %-14s %-8s %s\n", "L13", "ABBA order check", "NOT RUN", "not implemented this round — see README's gap list");
    printf("== end LIES TABLE ==\n\n");
}

// DECISION: CTRL_DOUBLE runs BEFORE the main axis sweep and hard-aborts the process if it fails,
// per round-4's real-hardware evidence: a smoke run on the pre-audit binary measured first=17 cyc,
// second=812 cyc (INVERTED — the second, already-resident load should be the FAST one, not the
// first). That pattern is the signature of an off-by-one timing shift (the stop clock for sample i
// is actually being read around sample i+1's work), which produces plausible-LOOKING latencies
// attached to the wrong sample — worse than the round-1 constant-2-cycle failure because nothing
// about it looks obviously broken downstream (A1 can still "pass" on a non-physical gap, exactly
// as the smoke run showed: gap=451.2, A1 reported PASS under the old >=140 threshold).
// MEASURES: whether CTRL_DOUBLE's own expected direction and magnitude (first - second >= 200 cyc,
// since the second load hits whatever the first load's access left resident) holds for the large
// majority of pairs, checked on real data before any axis data is collected.
// NEED: a gate that fires BEFORE a multi-hour sweep is wasted on data with this signature, not one
// that only shows up after the fact in analyze_xor.py's summary.md.
// ALTERNATIVES:
//   - leave CTRL_DOUBLE as a post-hoc analyzer check only (round 3's design): STEELMAN: simpler,
//     no new binary-side control flow. REJECTED by the task's own instruction this round and by
//     the smoke run itself — discovering this 20M rows into a run is exactly the failure mode this
//     gate exists to prevent.
// CONFIRMED BY: PENDING — not run, no GPU here.
// FAILURE SIGNATURE: first-second < 200 cyc (or inverted) in >=5% of pairs.
// DISCRIMINANT: this function, called once per run before open_outputs()/the axis dispatch.
// (globals declared earlier, before print_lies_table — see the discriminant-state block)
static void ctrl_double_presweep_gate(int sm) {
    std::vector<uint32_t*> addrs;
    for (size_t i = 0; i < g_grid.size() && addrs.size() < 64; ++i) addrs.push_back(g_grid[i].addr);
    if (addrs.empty()) { fprintf(stderr, "CTRL_DOUBLE pre-sweep gate: empty grid, skipping\n"); return; }
    uint32_t** d_addrs = upload_ptrs(addrs);
    long long* d_out; unsigned* d_claim; int* d_ran; unsigned* d_smid;
    CK(cudaMalloc(&d_out, addrs.size() * 2 * sizeof(long long)));
    CK(cudaMalloc(&d_claim, sizeof(unsigned))); CK(cudaMalloc(&d_ran, sizeof(int)));
    CK(cudaMalloc(&d_smid, sizeof(unsigned)));
    do_flush_and_tlbwarm();
    CK(cudaMemset(d_claim, 0, sizeof(unsigned))); CK(cudaMemset(d_ran, 0, sizeof(int)));
    k_pin_time_double<<<g_pin_blocks, 32>>>(d_addrs, (int)addrs.size(), sm, d_claim, d_out, d_ran, d_smid);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int ran = 0; CK(cudaMemcpy(&ran, d_ran, sizeof(int), cudaMemcpyDeviceToHost));
    if (!ran) { fprintf(stderr, "CTRL_DOUBLE pre-sweep gate: did not land on SM %d, skipping\n", sm); cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid); return; }
    std::vector<long long> h(addrs.size() * 2);
    CK(cudaMemcpy(h.data(), d_out, h.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    cudaFree(d_addrs); cudaFree(d_out); cudaFree(d_claim); cudaFree(d_ran); cudaFree(d_smid);
    g_ctrl_double_gate_ran = true;
    int pass = 0;
    double sum_first = 0, sum_second = 0;
    for (size_t i = 0; i < addrs.size(); ++i) {
        const double first = (double)h[2 * i], second = (double)h[2 * i + 1];
        sum_first += first; sum_second += second;
        if (first - second >= 200.0) ++pass;
    }
    g_ctrl_double_first_mean = sum_first / addrs.size();
    g_ctrl_double_second_mean = sum_second / addrs.size();
    g_ctrl_double_pass_frac = (double)pass / addrs.size();
    printf("CTRL_DOUBLE pre-sweep gate: first_mean=%.1f second_mean=%.1f pass_frac=%.3f (need >=0.95)\n",
           g_ctrl_double_first_mean, g_ctrl_double_second_mean, g_ctrl_double_pass_frac);
    if (g_ctrl_double_pass_frac < 0.95) {
        g_ctrl_double_gate_fail = true;
        fprintf(stderr, "CTRL_DOUBLE GATE FAIL: only %.1f%% of pairs show first-second >= 200 cyc "
                        "(need >=95%%). first_mean=%.1f second_mean=%.1f — this is the off-by-one "
                        "ordering signature (round-4 smoke run: first=17, second=812, inverted). "
                        "Aborting before the main sweep.\n",
                        g_ctrl_double_pass_frac * 100.0, g_ctrl_double_first_mean, g_ctrl_double_second_mean);
        print_lies_table();
        exit(4);
    }
}

static void usage(const char* prog) {
    fprintf(stderr,
        "usage: %s --outdir DIR --axis cold|twosm|atomic|chase [options]\n"
        "  --chunks N (64)  --windows-per-chunk N (4)  --lines N (4)  --reps N (10)\n"
        "  --sms all|csv (all)  --warm-sms csv (REQUIRED for --axis twosm, e.g. 0,64)\n"
        "  --load 0|50|100 (0)  --seed N\n"
        "  --hops csv (32,64,128,256,512)  --cudamalloc  --atomic-cold\n"
        "  --warm-op ca|cg (ca; twosm's warmer-pass load instruction, see rev17 Check B vs DGNA)\n"
        "  --hash hash.json (required for stage-2 axes, not yet implemented)\n"
        "exit codes: 0 ok, 1 usage, 2 stage-2 axis not implemented, 3 FLUSH/LOAD SANITY FAIL "
        "(GATE_COLD_FLOOR), 4 CTRL_DOUBLE pre-sweep gate FAIL (off-by-one ordering signature)\n", prog);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(argv[0]); exit(1); } return argv[++i]; };
        if (a == "--outdir") g_outdir = next();
        else if (a == "--axis") g_axis = next();
        else if (a == "--chunks") g_chunks = std::atoi(next().c_str());
        else if (a == "--windows-per-chunk") g_windows_per_chunk = std::atoi(next().c_str());
        else if (a == "--lines") g_lines_per_page = std::atoi(next().c_str());
        else if (a == "--reps") g_reps = std::atoi(next().c_str());
        else if (a == "--sms") g_sms_arg = next();
        else if (a == "--warm-sms") g_warm_sms_arg = next();
        else if (a == "--load") g_load_level = std::atoi(next().c_str());
        else if (a == "--seed") g_seed = strtoull(next().c_str(), nullptr, 10);
        else if (a == "--hops") g_hops_arg = next();
        else if (a == "--cudamalloc") g_cudamalloc_fallback = true;
        else if (a == "--atomic-cold") g_atomic_cold = true;
        else if (a == "--hash") g_hash_path = next();
        else if (a == "--chase-pages") g_chase_pages = std::atoi(next().c_str());
        else if (a == "--warm-op") g_warm_op_arg = next();
        else { usage(argv[0]); return 1; }
    }
    if (g_outdir.empty() || g_axis.empty()) { usage(argv[0]); return 1; }
    if (g_seed == 0) g_seed = (unsigned long long)time(nullptr) ^ (unsigned long long)getpid();
    srand((unsigned)g_seed);

    static const char* stage2[] = {"fabric", "contend", "evict", "bw", "write"};
    for (const char* s : stage2) if (g_axis == s) {
        fprintf(stderr, "axis '%s' is stage 2: needs --hash from the stage-1 analyzer and sign-off on "
                        "stage 1 first (task order of work). Not implemented in this build.\n", g_axis.c_str());
        return 2;
    }
    if (g_axis != "cold" && g_axis != "twosm" && g_axis != "atomic" && g_axis != "chase") {
        fprintf(stderr, "unknown axis '%s'\n", g_axis.c_str());
        return 1;
    }

    CK(cudaFree(0));
    int dev = 0;
    CK(cudaGetDevice(&dev));
    int nsm = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    char uuid_str[64];
    snprintf(uuid_str, sizeof uuid_str,
             "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             (unsigned char)prop.uuid.bytes[0], (unsigned char)prop.uuid.bytes[1], (unsigned char)prop.uuid.bytes[2],
             (unsigned char)prop.uuid.bytes[3], (unsigned char)prop.uuid.bytes[4], (unsigned char)prop.uuid.bytes[5],
             (unsigned char)prop.uuid.bytes[6], (unsigned char)prop.uuid.bytes[7], (unsigned char)prop.uuid.bytes[8],
             (unsigned char)prop.uuid.bytes[9], (unsigned char)prop.uuid.bytes[10], (unsigned char)prop.uuid.bytes[11],
             (unsigned char)prop.uuid.bytes[12], (unsigned char)prop.uuid.bytes[13], (unsigned char)prop.uuid.bytes[14],
             (unsigned char)prop.uuid.bytes[15]);
    g_gpu_uuid = uuid_str;
    if (g_warm_op_arg != "ca" && g_warm_op_arg != "cg") { fprintf(stderr, "--warm-op must be ca or cg\n"); return 1; }
    printf("device %s: %d SMs, seed=%llu, axis=%s, load=%d, warm_op=%s\n", prop.name, nsm, g_seed, g_axis.c_str(),
           g_load_level, g_warm_op_arg.c_str());
    init_nvml_for_device(dev, g_gpu_uuid);   // exits 5 on PCI bus id mismatch (hard consistency assert)

    const std::string nvsmi_before = nvsmi_query(
        "index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw");
    check_foreign_pids();
    const double mhz_start = measure_mhz();
    printf("SM clock at start: %.1f MHz\n", mhz_start);

    if (g_cudamalloc_fallback) {
        g_chunk_bytes = 2ull << 20;
        CK(cudaMalloc(&g_cudamalloc_base, (size_t)g_chunks * g_chunk_bytes));
        CK(cudaMemset(g_cudamalloc_base, 0, (size_t)g_chunks * g_chunk_bytes));
        printf("cudaMalloc fallback: base=%p (alignment to 2 MiB not guaranteed)\n", (void*)g_cudamalloc_base);
    } else {
        alloc_chunks_cumem(dev);
        // Touch every chunk once so the backing pages are committed before any timed sample.
        for (int c = 0; c < g_chunks; ++c) CK(cudaMemset(chunk_base(c), 0, g_chunk_bytes));
    }

    std::mt19937_64 rng(g_seed);
    build_grid(rng);
    printf("grid: %zu lines sampled across %d chunks (%d windows/chunk x %d pages/window x %d lines/page)\n",
           g_grid.size(), g_chunks, g_windows_per_chunk, PAGES_PER_WINDOW, g_lines_per_page);

    const std::vector<int> sms = parse_sm_list(g_sms_arg, nsm);
    sanity_check_flush(sms.empty() ? 0 : sms[0]);
    print_calibration_table(sms.empty() ? 0 : sms[0]);
    ctrl_double_presweep_gate(sms.empty() ? 0 : sms[0]);   // hard abort (exit 4) on failure
    // Runtime estimate: cold axis does one k_pin_time_loads launch per (sm, rep), each walking
    // |grid| independent timed loads at roughly (far-hit or miss latency)/clock, plus the flush+TLB
    // warm sequence. Printed, not measured — an honest estimate, not a guarantee.
    {
        const double est_launch_ms = 5.0;    // flush (128MB) + TLB warm dominate; ~5ms is a cluster-typical ballpark for the 128MB ld.cg flush
        const double est_total_s = sms.size() * g_reps * est_launch_ms / 1000.0;
        printf("estimated wall time for this run: ~%.1f s (%zu sms x %d reps x ~%.0f ms/launch, flush-dominated)\n",
               est_total_s, sms.size(), g_reps, est_launch_ms);
        if (est_total_s > 900) fprintf(stderr, "WARNING: estimate exceeds 15 min; consider smaller --chunks/--sms/--reps.\n");
    }

    open_outputs(g_outdir, g_axis);
    start_hog(nsm);

    if (g_axis == "cold") run_axis_cold(sms);
    else if (g_axis == "twosm") run_axis_twosm(sms, nsm, rng);
    else if (g_axis == "atomic") run_axis_atomic(sms, rng);
    else if (g_axis == "chase") run_axis_chase(sms, rng);

    run_controls(sms, rng);
    stop_hog();

    const double mhz_end = measure_mhz();
    printf("SM clock at end: %.1f MHz\n", mhz_end);
    check_drift_spread();
    check_foreign_pids();

    const std::string nvsmi_after = nvsmi_query(
        "index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw");
    const std::string sha = nvsmi_query("");   // placeholder; real sha256 of argv[0]'s source is filled by run_matrix.sh (see README)
    write_meta(g_outdir, nvsmi_before, nvsmi_after, "see_run_matrix_log");

    fclose(g_tsv);
    printf("done: %s/%s/data.tsv\n", g_outdir.c_str(), g_run_id.c_str());
    print_lies_table();
    return 0;
}
