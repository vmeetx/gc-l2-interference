# Annotated reference: h100_verify_rev17_w50build.cu

Companion document, not a code change. Covers every function, kernel, and struct in
`h100_verify_rev17_w50build.cu` (the confirmed canonical source of the cluster's W50 data,
`git hash-object` = `99ad9f5bc3ebc24d4b5f37515bbd2560b2b0053f`), in file order. For each one:
**WHAT** it does, **API CHOICE** — every CUDA/C++ primitive used, explained the first time it
appears (why this one and not the obvious alternative), and **ALTERNATIVE** — where a different
choice might serve the file's actual goal better. The goal, throughout: measure H100 L2-cache /
NUMA-partition interference latency with the fewest possible confounds — no dead code, no
reordering across the timed region, no unintended caching layer, no host-side scheduling noise.

Line numbers are exact, from `grep -n` on the current file.

---

## §0 Utilities

### `fmt()` — line 46
**WHAT**: `vsnprintf`-based sprintf-to-`std::string`, called twice (measure length, then fill)
so the result is never truncated.
**API CHOICE**: `vsnprintf(nullptr, 0, ...)` to measure, then a second real call. The obvious
one-shot alternative is a fixed `char buf[256]` and `snprintf` into it — the file avoids that
because several call sites format long strings (verdict details, calibration keys) that would
silently truncate in a fixed buffer. `std::string::data()` (not `&s[0]`) requires C++17, matching
the file's `-std=c++17` build line.
**ALTERNATIVE**: none better for this job — `std::ostringstream` would avoid the two-pass dance
but is slower and more verbose for printf-style format strings, which is all this file ever needs.

### `Stat` struct + `Stat::compute()` — line 59
**WHAT**: sorts a vector of doubles and reads off p50/p25/p75/p95/p99/mean.
**API CHOICE**: `std::sort` + indexing, not a running percentile estimator (e.g. t-digest).
Correct here because every call site has the full sample in memory already (at most ~10⁴ points)
and only computes the stat once — a streaming estimator would be solving a problem this file
doesn't have (unbounded streams), at the cost of approximation error this file doesn't want.
**ALTERNATIVE**: none — exact percentiles on an in-memory array is the right tool for this size.

### Calibration writer: `cal_open/cal_str/cal_f64/cal_i64/cal_bool/cal_write/cal_close` — lines 81–102
**WHAT**: accumulates `"key": value` strings in a vector and rewrites the whole `calibration.json`
file from scratch (`fopen(path, "w")`) on every `cal_write(false)` call throughout the run, so a
crash mid-run still leaves a readable (if `"complete": false`) JSON.
**API CHOICE**: hand-rolled string building + plain `fopen`/`fprintf`, not a JSON library (no
nlohmann/json, no RapidJSON). For a single flat object with a few dozen scalar keys, a real JSON
library is overhead this file doesn't need — every value here is a string/double/int64/bool, no
nesting, no escaping beyond `cal_str`'s own (fragile: it does **not** escape embedded quotes in
its value, which `cal_str("device_name", ...)` could in principle hit from a GPU name string, a
real though currently unobserved bug).
**ALTERNATIVE**: for a file this size, hand-rolled is fine; the one place a real library would
earn its keep is exactly that unescaped-quote gap — a one-line `std::string` replace of `"` → `\"`
in `cal_str` closes it without pulling in a dependency. `fopen(path, "w")` (full truncate-and-
rewrite) instead of appending is deliberate and correct: it means a reader never sees a
half-written trailing line, and the "every entry gets a trailing comma, the close line has none"
trick avoids tracking "is this the first entry" state.

### `Verdict` enum + `verdict_str[]` + `VerdictRow` + `push_verdict()` — lines 104–122
**WHAT**: a tiny structured-logging shim: each verdict is appended to a vector and printed
immediately.
**API CHOICE**: plain array-of-struct + `printf`, not a logging library. Same reasoning as the
calibration writer — the volume and structure here (a few dozen rows, one schema) doesn't justify
one.
**ALTERNATIVE**: none needed.

---

## §1 Topology

### `Topo` struct + `g_topo` — line 124
**WHAT**: holds device properties and four derived working-set sizes (`victim_elems`,
`above_elems`, `below_elems`, `flush_elems`, `bw_elems`), plus the two latency references
(`l2_lat`, `hbm_lat`) that every later threshold in the file is built from.
**API CHOICE**: a single global struct (`g_topo`), not a class passed by reference everywhere.
Pragmatic for a single-GPU, single-run CLI tool — there is exactly one topology for the process's
lifetime, so a global is not the design smell it would be in a library.
**ALTERNATIVE**: for the stated goal (interference measurement), the one thing worth adding here
that is conspicuously absent is a page-size/alignment field — `Topo` records L2 size and SM count
but never records or checks the allocator's actual page granularity (see `chase_fill` below, and
item H9/B2 from the W50 audit: **no code anywhere in this file checks allocation alignment**).

### `topology()` — line 149
**WHAT**: fills `g_topo` from `cudaGetDeviceProperties`, and critically raises the device's
persisting-L2 budget to its hardware max via `cudaDeviceSetLimit`.
**API CHOICE**: `cudaGetDeviceProperties` (one call, one struct) rather than the newer
per-attribute `cudaDeviceGetAttribute` calls. For a one-shot startup read of a dozen+ fields,
the struct form is strictly less code and no slower — `cudaDeviceGetAttribute` earns its keep
only when you need one or two specific attributes without paying for the whole struct fetch, which
isn't the case here.
`cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, p.persistingL2CacheMaxSize)` is the API that
makes the later §12 "S12 persisting-L2 mechanism" arms possible at all — without raising this
limit from its (smaller) default, `cudaStreamSetAttribute`'s `accessPolicyWindow` later in the
file would be asking for a persisting budget the device hasn't been told it's allowed to grant.
**ALTERNATIVE**: none better for a one-time topology read.

### `chase_fill()` — line 237
**WHAT**: builds a single-cycle pointer-chase permutation (Knuth shuffle on the host, verified by
walking the cycle before upload) and uploads it with `cudaMalloc` + `cudaMemcpy`.
**API CHOICE**: `cudaMalloc` (plain device allocation) — **every** allocation in this file, no
exceptions. Confirmed by direct grep: no `cuMemCreate`, `cuMemAddressReserve`, `cuMemMap`, or
`cudaMallocManaged` call exists anywhere in `h100_verify_rev17_w50build.cu`. `cudaMalloc` is the
right call when you don't care *where* the allocation physically lands, only that it's resident
device memory — which is true for most CUDA code, but leaves this file with zero control over,
or visibility into, the physical placement its own partition/NUMA questions are actually about.
**CORRECTION (round 5): the earlier draft of this entry recommended `cuMemCreate`/
`cuMemAddressReserve`/`cuMemMap` at 2 MiB granularity as a concrete fix. That claim is withdrawn**
— it asserted a level of placement control (choosing *which* L2 partition or NUMA domain a
physical page lands in) that this file never attempted to verify these APIs actually provide on
this hardware; the VMM API controls allocation *granularity*, not partition/NUMA *selection*,
and asserting the stronger claim without having checked it against the actual driver/hardware
behavior was overreach. The accurate, narrower statement stands: this file cannot see or control
where any of its buffers land, which is a real gap against its own stated goal — but the specific
remedy needs verifying against real placement-control APIs before being recommended as a fix,
not assumed here.

### `upload_u32()` — line 266
**WHAT**: `cudaMalloc` + `cudaMemcpy(..., HostToDevice)`, factored out of several call sites
(the file's own `F9` changelog entry).
**API CHOICE**: same `cudaMalloc` as above — see `chase_fill`'s entry; this function is never
actually called anywhere else in the file (dead code, confirmed by grep in the earlier audit:
D-01 in the prior REPO_REPORT), so its API choice doesn't currently matter in practice.
**ALTERNATIVE**: n/a — remove it, or use it, since right now it's declared and not referenced.

---

## F1: DCE probe

### `k_dce_probe()` — line 281
**WHAT**: single-warp, single-thread chase over a small (~1% of L2) array, timed with `clk_dep`
(see below), to detect whether `ptxas` eliminated the load chain as dead code.
**API CHOICE, `clk_dep()`** (defined earlier at the very top of §2, not shown in this file's
listed functions because it's a one-line inline `__device__` function): `asm volatile("mov.u64
%0, %%clock64;" : "=l"(t) : "r"(dep) : "memory")`. **CORRECTION (round 5, F35): this does NOT
force a dependency**, despite appearances. `dep` is passed as an input operand, but the asm
*template string* never references it (`%1` does not appear in `"mov.u64 %0, %%clock64;"`), so
nothing makes the hardware wait for `dep`'s value before the clock read issues — confirmed
directly from this file's own compiled SASS (`CS2R SR_CLOCKLO`, which takes no source register
at all, consistent with carrying no such dependency). The `:"memory"` clobber is a *compiler*
ordering barrier against other memory operations around the asm statement; it is not a data
dependency on `dep` and does not make the GPU's scoreboard wait on an outstanding load. Passing
an unused operand to `asm volatile` is exactly the DCE-prevention idiom this file uses elsewhere
(`k_flush`'s sentinel store, etc.) — it can stop the *compiler* from proving the load is dead,
but it is a weaker guarantee than true data-dependency ordering, and this file's own F1 DCE-probe
mechanism exists precisely because that weaker guarantee was not trusted to be sufficient on its
own.
**API CHOICE, `asm volatile(...)`**: `volatile` here is load-bearing, not decorative — without it,
`ptxas` can hoist/sink/CSE the asm block like any other side-effect-free expression. `ld.global.cg`
(cache-at-L2-only, bypass L1) is the specific cache operator chosen because this file's entire
purpose is measuring L2, not L1 — `ld.global.ca` (cache at all levels) would let L1 hits mask the
L2-partition signal this file exists to measure.
**ALTERNATIVE**: the file's own header comment admits the real gap: `ld.global.cg` in PTX does
not *guarantee* `LDG.E.CG` in SASS on sm_90 — `ptxas` may legally emit `LDG.E.STRONG.GPU` or
`LDG.E.SYS` instead, silently changing which cache level is actually bypassed. The file's comment
says "[SASS: verify post-compile]" and leaves it there; `check_sass.sh` (built in a later session,
not part of this file) is the actual fix — this file alone does not close that gap.

### `dce_probe_check()` — line 302
**WHAT**: runs `k_dce_probe` twice (warmup, then measurement), and wraps everything in a
`try`/`catch` so a probe failure degrades to a `WARN`, not a crash.
**API CHOICE**: `try { ... } catch (const std::exception&) / catch (...)` around CUDA calls that
mostly go through the `CK()` macro, which itself calls `exit(1)` on any CUDA error — meaning the
try/catch here can only ever catch a non-CUDA exception (e.g. `std::bad_alloc` from the
`std::vector` inside `chase_fill`), not a CUDA failure, since `CK()` never throws. This is a real
mismatch between the comment's stated intent ("probe failure degrades to WARN") and what the code
can actually catch.
**ALTERNATIVE**: if graceful CUDA-error degradation is actually wanted here, `CK()` would need a
throwing variant for this one call site, or this function should check `cudaGetLastError()`
directly instead of relying on an exception that `CK()`'s `exit(1)` preempts.

---

## §2b Clock calibration + L2 flush

### `k_clock_ramp()` — line 356
**WHAT**: busy-work kernel (XOR a counter in a loop) run for 400 ms wall-clock to bring the SM
clock up from idle before calibration.
**API CHOICE**: `if (v == 0xdeadbeef) *sink = v;` — a conditional, almost-never-true store to
prevent the compiler from proving the whole loop is dead and eliding it. This is the file's
standard DCE-prevention idiom, reused verbatim at `k_flush`, `k_warm`, `k_bw`'s inner accumulator,
etc.
**ALTERNATIVE**: none needed — this kernel's output is deliberately discarded; only its side
effect (heating the clock) matters, and the sentinel-store trick is the cheapest way to stop the
compiler from noticing that and removing the loop.

### `k_clock_probe()` — line 362
**WHAT**: times a fixed `clock64()` span (one read before, one after, a dummy accumulator loop in
between) on a single thread.
**API CHOICE**: `clock64()` directly (no `asm volatile` wrapper here, unlike `clk_dep` above) —
safe in this specific case because the surrounding loop's own accumulator (`acc`) is itself the
thing stored to `out[1]`, giving the compiler a real dependency without needing the explicit
operand trick. `%clock64` (SM-local cycle counter) rather than `%globaltimer` (device-wide,
nanosecond-resolution, shared across SMs) is the right choice for calibrating *this SM's* clock
rate specifically, since `warmup_and_clock()` uses the result against host wall time to derive a
GHz figure for the one SM the kernel ran on.
**ALTERNATIVE**: none — `clock64` is the correct timer for "how fast is this SM running," which is
the question being asked.

### `warmup_and_clock()` — line 372
**WHAT**: runs the 400 ms ramp, then two calibration passes, keeping the better (higher GHz)
reading.
**API CHOICE, host timing**: `std::chrono::steady_clock`/`high_resolution_clock`, not
`gettimeofday` or CUDA events. `steady_clock` for the ramp's wall-clock deadline is correct
specifically because it's monotonic (immune to system clock adjustments mid-ramp), which
`high_resolution_clock` is not guaranteed to be on every platform — a subtle inconsistency in this
file: the ramp loop uses `steady_clock` but the actual GHz-measurement timing a few lines later
switches to `high_resolution_clock`. On a glibc/Linux target (the file's actual deployment target)
these are typically the same underlying clock, so it's not a bug in practice, just not what the
two different clock-type choices would suggest to a careful reader.
**ALTERNATIVE, for timing the GPU side specifically**: CUDA events (`cudaEventRecord` +
`cudaEventElapsedTime`) measure GPU-side elapsed time without the host-side scheduling jitter that
`cudaDeviceSynchronize()` + a host `chrono` read-out necessarily includes (kernel-launch latency,
driver queuing). For calibrating the SM's own clock this file is actually trying to divide out
that host overhead by using a large enough iteration count that it's negligible — reasonable for
*this* purpose, but every other wall-clock timing in the file (e.g. `dispatch_surface()`) would be
tighter with CUDA events instead of `high_resolution_clock` around `cudaDeviceSynchronize()`.

### `host_read_sm_clock()` — line 412
**WHAT**: a standalone, repeatable version of the same GHz-measurement technique, called per
sweep point later (§10) to track clock drift during a long run.
**API CHOICE**: identical to `warmup_and_clock`'s inner loop — `k_clock_probe` + host `chrono`.
Duplicated rather than refactored to share code with `warmup_and_clock` (a minor, harmless
redundancy, not an API choice issue).
**ALTERNATIVE**: same CUDA-events note as above applies.

### `k_flush()` — line 433
**WHAT**: two streaming passes (second pass offset by half the buffer) over a 2×L2-sized buffer,
to evict L2 via plain capacity pressure.
**API CHOICE**: `ld.global.cs.u32` (cache-streaming / evict-first) via inline PTX, not `.cg` or
`.ca`. `.cs` is the only one of the three cache operators whose *explicit purpose* is "don't keep
this resident" — using `.ca` here would actively work against the function's own goal (it would
try to keep the flush buffer's lines warm, competing with whatever L2 content the flush is
supposed to be evicting on the *next* allocation that lands in the same sets).
**ALTERNATIVE**: `cudaCtxResetPersistingL2Cache()` (also called, right after `k_flush`, inside
`l2_flush()`) only evicts lines explicitly tagged `cudaAccessPropertyPersisting` — it is not a
substitute for capacity-pressure eviction of ordinary lines, which is exactly why the file uses
both, not one or the other. This split is correct, not redundant.

### `k_warm()` — line 458
**WHAT**: one `ld.global.ca.u32` per 32-byte sector (every 8th element), parallel across all
threads in the launch, to preload a buffer into L2 before a timed measurement.
**API CHOICE**: `ld.global.ca` (cache at all levels) here, the opposite operator choice from
`k_flush`'s `.cs` — correct, because this kernel's entire purpose is the reverse of `k_flush`'s:
make these lines resident, not evict them. The file's own comment is explicit that `.cg` was tried
and rejected for this role ("ld.global.cg fails to produce stable L2 residency on sm_90... Confirmed
by variant1 Check B"), which is a real, stated empirical finding, not a guess.
**API CHOICE**, `__launch_bounds__(256)` on the kernel declaration: caps the compiler's register
allocation assuming a 256-thread block, trading potential per-thread register headroom for
occupancy guarantees. Reasonable for a kernel whose body is this simple (one load, one XOR), where
there's no register pressure to trade away in the first place.
**ALTERNATIVE**: none better for the warm-up role specifically.

### `init_go_flag()` — line 475
**WHAT**: allocates one `cudaHostAllocMapped` uint32 (`h_go`), gets its device-visible address via
`cudaHostGetDevicePointer`, and sets it to 1 (released) by default.
**API CHOICE, `cudaHostAlloc(..., cudaHostAllocMapped)` instead of plain `cudaMalloc` + a
separate host buffer + `cudaMemcpy`**: this flag needs to be *written by the host while a kernel is
already running and polling it* — a plain device allocation can't be written from the host without
a `cudaMemcpy`, which itself requires either blocking synchronization or a stream, and race-conditions
against the exact in-flight kernel the write is trying to release. Mapped pinned memory gives both
sides (host store, device atomic-poll load) a path to the same physical page without a memcpy,
which is the whole point of the "host releases two kernels at the same instant" pattern used
throughout §10/§11.
**ALTERNATIVE**: CUDA's cooperative-groups grid-sync, or a `cudaStreamWaitEvent`-based release,
would avoid the busy-poll (`while (atomicAdd(...)==0){}`) entirely, but neither composes as simply
across *two independently-launched kernels on two different streams* (victim + stressor) that this
file needs to release in lockstep — the mapped-flag busy-poll is a legitimate, if blunt, tool for
exactly that cross-stream rendezvous.

### `init_flush_buf()` / `free_flush_buf()` / `l2_flush()` — lines 492/498/505
**WHAT**: allocate the flush buffer once at startup (not per-call), free it once at the very end;
`l2_flush()` runs the capacity-pressure kernel then resets any persisting-tagged lines.
**API CHOICE**: `cudaMalloc`, allocated once and reused, not freed/realloc'd per flush call. The
file's own in-code rationale (confirmed correct in the earlier W50 audit, and the "Rev10 rule"
alternative the user floated in that audit turned out not to exist anywhere in the codebase):
repeated `cudaMalloc`/`cudaFree` of a large buffer triggers deferred scrubbing costs on the driver
side (hundreds of ms per NVIDIA DevForum #281839) — allocate-once avoids paying that inside a
measurement loop.
**ALTERNATIVE**: none better for this specific allocate-reuse pattern. The one place this *could*
matter for the stated goal: like `chase_fill`, this buffer is also a plain `cudaMalloc` with no
placement control, so even the flush buffer's own physical location relative to the victim/
stressor is unobserved.

---

## §3 Latency ladder

### `LadderPoint` struct — line 520

### `k_chase()` — line 528
**WHAT**: the core per-round, per-hop timed chase kernel: `clk_dep` before, `hop8` (8 chained
`ldcg` hops, unrolled — defined earlier in §2, not separately listed here since it's a short inline
helper) across the chain, `clk_dep` after, difference stored per round.
**API CHOICE**: same `clk_dep`/`ld.global.cg` pattern as `k_dce_probe`, now used for the real
measurement rather than just a sanity probe. `round_lat` is an optional (`nullptr`-able) per-round
output array — a cheap way to get either an aggregate (`out_lat`) or the full distribution, from
one kernel, selected by whether the caller passes a buffer.
**ALTERNATIVE**: none better for a single-warp, single-thread, strictly-ordered chase — this is
exactly the shape that pointer-chase latency measurement wants (one outstanding memory op at a
time, so latency isn't hidden by MLP/pipelining).

### `ladder()` — line 557
**WHAT**: the big sweep from 1 MB to 60 MB of chase-array size, 8 reps of 1024 rounds each per
size, computing p50/p95/p99 per size and locating the L2→HBM "cliff."
**API CHOICE**: re-runs `chase_fill` + `cudaFree` *inside* the loop, once per size (60 allocate/
free cycles) — in tension with the "allocate once" lesson the file applies to the flush buffer
just a few hundred lines earlier (`init_flush_buf`'s own comment cites DevForum #281839 for exactly
this cost). Each ladder point is a different size, so reuse isn't trivially possible the way it was
for the flush buffer, but a pre-allocated max-size buffer with a per-point "active length" could
avoid the 60 separate `cudaMalloc`/`cudaFree` round-trips.
**ALTERNATIVE**: pre-size one 60 MB buffer once, and vary only the pointer-chase length (number of
elements actually walked) within it per ladder point — avoids the scrubbing-cost risk this file
elsewhere goes out of its way to avoid.

---

## §4 Partition probe

### `k_partition_hops()` — line 684
**WHAT**: per-hop (not per-round-averaged) latency samples from a single dependent chase, so a
bimodal near/far L2-partition split isn't washed out by averaging.
**API CHOICE**: identical `clk_dep`/`ldcg` pattern, deliberately *not* reusing `k_chase`'s
aggregate-then-divide approach — the file's own comment is explicit about why: averaging would
hide exactly the bimodal structure this probe exists to find.
**ALTERNATIVE**: none — correct tool for the question.

### `partition_probe()` — line 703
**WHAT**: warms a victim-sized array, takes 4096 per-hop samples, then runs an *adaptive* 1-D
k-means (chooses k from a histogram peak count, not a fixed k=2) to find the partition split.
**API CHOICE, hand-rolled k-means instead of a library (e.g. Thrust, a BLAS-backed clustering
call)**: for 1-D data with a handful of clusters and a few thousand points, a from-scratch
iterate-to-convergence loop is simpler and has zero new dependencies — entirely adequate here.
**API CHOICE, the embedded `/* DIAGNOSTIC_START */.../* DIAGNOSTIC_END */` block**: the file's own
comment flags this as "TEMPORARY... remove after one confirmed cluster run" — it is still in the
file. This is the single clearest "this API/approach should not still be here" marker in the whole
source: a histogram-based automatic *k* selection that was meant to be replaced by a confirmed
constant, left live in what is now the canonical data-producing build.
**ALTERNATIVE**: for the stated goal, a *fixed* k=2 (near/far) with the current adaptive logic kept
only as an offline diagnostic (not gating the actual measurement) would make every run's partition
split comparable to every other run's — right now, two runs that happen to produce a slightly
different histogram shape can silently choose different *k*, changing what "the partition split"
even means between them.

---

## §5 Bandwidth

### `k_bw()` — line 882
**WHAT**: each thread does 64 streaming loads (`ld.global.cs`, evict-first) from pseudo-random
offsets, accumulates bytes moved via one atomic add per block.
**API CHOICE**: `extern __shared__ uint32_t s[]` (dynamically-sized shared memory, size passed at
launch) rather than a statically-sized `__shared__` array — lets the same kernel be launched with
different block sizes without recompiling a template per size. `.cs` (evict-first) is correct here
for the same reason as `k_flush`: a bandwidth probe wants to measure raw streaming throughput, not
accidentally benefit from L2 residency across its own repeated accesses.
**ALTERNATIVE**: none better for a pure streaming-bandwidth probe.

### `bandwidth()` — line 905
**WHAT**: host-side driver for `k_bw`: allocate, zero, launch, time with `chrono` +
`cudaDeviceSynchronize`, compute GB/s.
**API CHOICE**: same host-timing pattern as `warmup_and_clock` — see that entry for the
CUDA-events alternative, which would apply here too (removes host-side launch/sync overhead from
the measured interval, at the cost this file apparently judges acceptable given the long, high
per-byte-cost kernel this is timing — 4×L2 of streaming loads dwarfs launch overhead, so the
simpler chrono approach is a reasonable tradeoff for *this specific* call site, unlike shorter
kernels in the file).

---

## §6 Occupancy census

### `k_census()` — line 940
**WHAT**: every thread reads its own `%smid`, does one `atomicAdd` to a global counter, and sets
one bit per active SM in a bitmask via `atomicOr`.
**API CHOICE**: `atomicOr(sm_used + smid/32, 1u << (smid%32))` — a 32-way bit-packed atomic set,
not one `atomicExch` per SM or (worse) a full `cudaMemcpy`-per-SM readout. This is the standard,
correct pattern for "mark which of N small integers were seen" with minimal memory traffic and no
false negatives from races (every setting thread ORs its own bit; ORs from different threads never
clobber each other's bits).
**ALTERNATIVE**: none better for this exact query.

### `occupancy_census()` — line 951
**WHAT**: launches `k_census` with `blocks = sm_count*4` to try to force every SM to get at least
one block, reads the bitmask back, counts set bits with `__builtin_popcount`.
**API CHOICE**: `__builtin_popcount` (a GCC/Clang host-side builtin) rather than a hand-written
bit-counting loop — correct and idiomatic; this runs on the host after the `cudaMemcpy`, not on
the device, so it's not a CUDA API question at all, just an efficient host bit-count.
**ALTERNATIVE**: none needed.

---

## §7 Shared-memory ladder (optional)

### `k_smem_lat()` — line 985
**WHAT**: builds a pointer-chain *in shared memory* at kernel-launch time, then chases it, timing
with the same `clk_dep` pattern.
**API CHOICE**: `extern __shared__ uint32_t s[]` again, dynamically sized — correct for sweeping
multiple shared-memory footprint sizes from one kernel binary (see `smem_ladder` below).
**ALTERNATIVE**: none better — this is specifically probing shared-memory latency, so shared
memory is the only correct storage choice by construction.

### `smem_ladder()` — line 1002
**WHAT**: sweeps shared-memory sizes from 4 KiB to 98 KiB (capped at the device's
`sharedMemPerMultiprocessor`), one `k_smem_lat` launch per size.
**API CHOICE**: reads the per-size cap from `g_topo.shared_per_sm` (queried once in `topology()`
via `cudaGetDeviceProperties`) rather than hardcoding Hopper's known shared-memory size — correct
portability practice, consistent with the file's general stance of reading hardware limits at
runtime rather than hardcoding them (see also `persistingL2CacheMaxSize`).
**ALTERNATIVE**: none better.

---

## §8 Dispatch surface

### `k_null8()` — line 1028
**WHAT**: a minimal kernel (one atomic add, only on thread 0 of block 0) used purely to measure
launch/dispatch overhead.
**API CHOICE**: deliberately *not* using `ld.global` or any memory traffic at all — the whole
point is to measure the floor cost of "launch N blocks and have them all start," not memory
latency, so the kernel body is kept as close to empty as possible while still doing one
observable, non-eliminable thing.
**ALTERNATIVE**: none better for isolating dispatch overhead specifically.

### `Mapped` struct — line 1035
**WHAT**: a tiny RAII wrapper around `cudaHostAlloc(..., cudaHostAllocMapped)` +
`cudaHostGetDevicePointer`, freeing in its destructor.
**API CHOICE**: same mapped-pinned-memory API as `init_go_flag`, now wrapped in a constructor/
destructor pair instead of a pair of free functions — a reasonable, if locally inconsistent (two
different idioms for the same underlying API elsewhere in the file), use of RAII for a resource
that's acquired and released within one function's scope (`dispatch_surface`).
**ALTERNATIVE**: none better for this short-lived, scope-local use.

### `dispatch_surface()` — line 1047
**WHAT**: launches `k_null8` once as warmup, resets the counter, then times a second launch with
host `chrono` around `cudaDeviceSynchronize()`.
**API CHOICE**: same chrono-around-sync pattern as `bandwidth()`/`warmup_and_clock()`.
**ALTERNATIVE — this is the one place in the file the chrono-vs-events tradeoff matters most**:
"dispatch surface" is explicitly trying to measure launch/dispatch overhead, which is on the order
of microseconds — exactly the regime where host-side `chrono` + `cudaDeviceSynchronize`'s own
driver-call overhead is a *larger fraction of the measured quantity* than for any other timing
call in this file. CUDA events, recorded immediately before/after the launch on the same stream,
would subtract out host dispatch overhead and measure GPU-side launch-to-completion time more
precisely — ironic, since "dispatch surface" is the one measurement in the file most likely to be
confounded by the exact host-side overhead CUDA events exist to remove, and it's also the one
measurement REPO_REPORT.md's prior audit already flagged as reading the host-mapped-atomic cost,
not a pure kernel-dispatch floor (finding P4 in that audit).

### `k_smid_map()` — line 1072
**WHAT**: each thread writes its own `%smid` into an output array indexed by global thread id.
**API CHOICE**: same `%smid` inline-asm read as `k_census`, here without the atomic aggregation —
a direct, per-thread record instead of a bitmask summary.
**ALTERNATIVE**: n/a — this kernel is never launched anywhere in the file (dead code, D-01 from
the prior audit).

---

## §9 Green contexts (SM partitioning)

### `GreenCtx` struct (compiled-in variant) + `free_green()` + `green_section()` — lines 1079–1146
**WHAT** (only compiled when `NO_GREEN` is *not* defined, which it always is for the actual W50
build — see §13 provenance note below): splits the device's SMs into two disjoint groups via the
driver-level green-context API, for later SM-isolated interference comparisons.
**API CHOICE, `cuDevSmResourceSplitByCount` + `cuDevResourceGenerateDesc` + `cuGreenCtxCreate` +
`cuGreenCtxStreamCreate`** (the CUDA *driver* API, `cu*` not `cuda*`): green contexts are a driver-
level-only feature (as of this CUDA generation) — there is no runtime-API equivalent, so dropping
to the driver API here isn't a stylistic choice, it's the only way to get this capability at all.
The file steps down the requested SM count by 8 on failure (`for (int t = target; t >= 8; t -= 8)`)
because Hopper's `cuDevSmResourceSplitByCount` requires group sizes to be multiples of 8 and may
reject a given count for reasons not fully enumerated by the API — the retry loop is a pragmatic
way to find *some* working split rather than hardcoding one.
**ALTERNATIVE**: none better for true SM-level partitioning — this is the correct, and really the
only, tool for the job. The real gap (confirmed in the earlier W50 audit, finding H7/B8) is
operational, not a wrong API choice: **every W50 cluster run was built with `-DNO_GREEN`**, so this
entire, correctly-written section has never actually executed in any run that produced the
cluster's data. The code is right; it has simply never been exercised.

### `GreenCtx` struct (NO_GREEN stub variant) — line 1148
**WHAT**: a field-compatible dummy struct and two no-op functions, compiled in when `-DNO_GREEN` is
set (i.e., for every actual W50 build).
**API CHOICE**: a `#else` stub with matching field names (`sa, sb, sm_count`) rather than `#ifdef`-
guarding every call site that touches `g_green` — keeps the rest of the file (S11.5, S12_EXT,
Elvinger Fig3) compiling unchanged under either build mode, at the cost of those sections silently
doing nothing (gated by `g_green_ok == false`) rather than being visibly absent.
**ALTERNATIVE**: none better for this build-config-switch pattern — it's a reasonable way to avoid
`#ifdef` sprawl through the rest of a 3000-line file.

---

## §10 rho_confirm — core interference measurement

### `IterRec` / `OverlapGate` / `StressMeta` structs — lines 1160–1179
**WHAT**: `IterRec` is one victim round's result; `OverlapGate` (the file's own "F6" changelog
fix) bundles the temporal-gating window instead of four loose nullable arguments; `StressMeta`
carries extra stressor timing metadata, including `rounds_completed` — which, per the separate
W50-placement audit done earlier, is **always constructed with the literal `1`**, never an actual
count (see `run_warm_conc` and `run_conc` below).
**API CHOICE**: plain structs, no API question here — this is host-side bookkeeping.
**ALTERNATIVE**: n/a for the structs themselves; `StressMeta::rounds_completed`'s stub value is a
real gap flagged separately (not an API-choice issue).

### `k_victim()` — line 1181
**WHAT**: the timed victim chase: waits on `go_flag` (mapped-memory busy-poll, same pattern as
`init_go_flag`), then runs `n_rounds` of `clk_dep`+`hop8`+`clk_dep`, recording both cycle latency
and `%globaltimer` timestamps per round.
**API CHOICE, two timers in one kernel**: `clock64` (via `clk_dep`) for the actual per-round
*latency* (SM-local, cycle-accurate, cheap to read), and `%globaltimer` (device-wide, nanosecond-
resolution, expensive relative to clock64 but comparable *across different kernels/streams*) for
the *temporal overlap gate* used later in `collect()`. This is the right split: you cannot use
`clock64` to align events across the victim and stressor kernels (they're different streams,
possibly different SMs, with no shared epoch), but `%globaltimer` is shared device-wide and exactly
suited to "did these two kernels' time windows overlap."
**ALTERNATIVE**: none better — this dual-timer design is the correct answer to "I need both
precise per-hop latency and cross-kernel temporal alignment," which really do need two different
clocks.

### `k_stressor()` — line 1211
**WHAT**: many threads, each starting at a spread-out offset (`tid * 7919 % n`, a fixed prime
multiplier to decorrelate starting positions), doing `hop8` chases in a loop, checking a
`stop_flag` each round, recording the overall min-start/max-stop `%globaltimer` window via
`atomicMin`/`atomicMax`.
**API CHOICE**: `atomicMin`/`atomicMax` on `unsigned long long` globaltimer values, across
potentially hundreds of threads — the correct, lock-free way to reduce "earliest start, latest
stop" across many concurrent writers without a separate reduction pass. `volatile uint32_t*
stop_flag` read every round (not just once) is a deliberate, if costly, choice — it's what lets
the host cut the stressor short as soon as the victim finishes, rather than running it for its
full, much longer, `rounds` budget every time.
**ALTERNATIVE**: for the stated goal, this per-round mapped-memory poll is exactly the kind of
mechanism the follow-up `--stop-flag-device` arm (added in the rev17w patch, not in this base
file) exists to question — polling host-mapped memory every round has its own, currently
unmeasured, cost that could be confounding stressor throughput comparisons across runs/placements.
That's a real, open question this file's design raises but doesn't answer.

### `k_pressure()` — line 1244
**WHAT**: two streaming passes (second offset by half) over a buffer, same shape as `k_flush`, but
as a *stressor* for the `pressure_sweep` (§11.4c) experiment rather than a reset-to-clean operation.
**API CHOICE**: `ld.global.cs` (evict-first), same reasoning as `k_flush` — streaming pressure that
must displace victim lines, explicitly not residency-seeking.
**ALTERNATIVE**: none better.

### `collect()` — line 1262
**WHAT**: host-side filter: for each round, optionally apply the `OverlapGate` (keep only rounds
whose victim-start/stop both fall inside the stressor's observed active window).
**API CHOICE**: plain host-side loop over the already-copied-back arrays — no new API here, just
the logic that makes `%globaltimer`'s device-wide alignment actually useful.
**ALTERNATIVE**: n/a.

### `Rig` struct + `make_rig()`/`free_rig()` — lines 1288/1303/1331
**WHAT**: bundles every device buffer one "interference trial" needs (victim chain, stressor
chain, latency/timestamp outputs, sink, mapped stop-flag) and allocates/frees them together.
**API CHOICE**: `cudaHostAlloc(..., cudaHostAllocMapped)` again for `rig.d_stop` — same rationale
as `init_go_flag`: the host needs to flip this flag while the stressor kernel is already running
and polling it, without a blocking memcpy. Everything else in `Rig` is plain `cudaMalloc`.
**ALTERNATIVE**: `chase_fill`'s placement-control gap (see above) applies identically to
`rig.victim`/`rig.stressor` — this is where it would matter most, since `Rig` is the struct every
actual interference measurement in §10/§11 is built from.

### `wait_started()` — line 1342
**WHAT**: polls a host-readable timestamp array (`h_ts[0] == 0` means "not yet started") with a
hardware memory fence and a sleep between checks, up to a timeout.
**API CHOICE, `std::atomic_thread_fence(std::memory_order_acquire)`**: the file's own "F5"
changelog entry explains this precisely — on aarch64 (Grace Hopper), a bare `asm volatile(""
::: "memory")` is only a *compiler* barrier (stops instruction reordering) but not a *hardware*
fence (doesn't guarantee the CPU core actually observes the GPU's store to the mapped page before
re-reading it). `std::atomic_thread_fence(acquire)` maps to a real `dmb ish` instruction on
aarch64, which is the hardware-level guarantee this polling loop actually needs.
**API CHOICE, `std::this_thread::sleep_for(100µs)` instead of a tight spin**: avoids pegging a
host CPU core at 100% while waiting, at the cost of up to 100µs of added latency per wait — a
reasonable tradeoff for a one-time "has the kernel started" check, as opposed to the
per-round `stop_flag` poll inside `k_stressor`, which is device-side and has no such sleep
(correctly — a device-side busy-poll inside an active kernel has no equivalent "don't peg a core"
concern).
**ALTERNATIVE**: none better for this specific host-side polling role.

### `run_solo()` — line 1355
**WHAT**: flush, zero the output buffers, launch `k_victim` alone, copy back, filter with
`collect(..., nullptr)` (no gate — nothing to gate against since there's no concurrent stressor).
**API CHOICE**: `cudaMemcpy` (blocking, default stream) for the copy-backs — correct for a function
whose only job is to run one measurement and return its stats; no concurrency to protect against
`cudaMemcpy`'s synchronous nature here.
**ALTERNATIVE**: none better for a solo, non-concurrent measurement.

### `run_warm()` — line 1383
**WHAT**: preload the victim with `k_warm` (no flush after), then time it with `k_victim`; checks
`p50 <= 400` as a positive control that the victim is actually L2-resident, not silently serving
from HBM.
**API CHOICE**: a fresh `cudaMalloc`'d `d_lat`/`d_gt`/`d_sink` set per call, rather than reusing
`rig`'s own buffers — a minor inefficiency (allocate/free every call) that matters less here than
in `ladder()`'s loop, since `run_warm` is called a bounded, small number of times per run, not 60
times in a tight sweep.
**ALTERNATIVE**: reusing `rig`'s own `d_lat`/`d_gt` (sized identically) would avoid the repeated
allocate/free without changing any measured behavior — a clean, low-risk simplification, not a
different *API*, just a missed reuse opportunity.

### `run_warm_conc()` — line 1437
**WHAT**: the general concurrent-measurement workhorse: optionally skips the post-warm flush
(keeping the victim's warm lines), optionally sets a persisting-L2 access-policy window, launches
victim and stressor concurrently on two streams, releases both via the mapped `go_flag`, then
reads back the overlap-gate window.
**API CHOICE, `cudaStreamAttributeAccessPolicyWindow` + `cudaStreamSetAttribute`**: this is the
actual mechanism behind the §12 "persisting L2" mechanism-attribution arms — it tags a specific
address range (`base_ptr`, `num_bytes`) with a `hitRatio` and `hitProp = cudaAccessPropertyPersisting`,
telling the L2 controller to preferentially keep that range resident even under eviction pressure.
This is the *correct*, and really only, CUDA-level API for "ask L2 to persist this range" — there
is no other public API for cache-residency hinting at this granularity.
**API CHOICE, the ordering note in the file's own comment**: setting the access-policy window
*before* the warm preload (not after) is called out explicitly, with the reasoning that the
opposite order (Rev10's bug) tags only the timed kernel's own accesses, not the warm preload's —
a real, previously-fixed bug class in exactly this API's usage pattern.
**API CHOICE, `cudaCtxResetPersistingL2Cache()` + resetting the window + `cudaDeviceSetLimit(...,
0)` in the teardown**: the file's own comment explains the *order* matters here too — stop tagging
new accesses, then drop currently-tagged lines, then release the budget; skipping the middle step
would leave old persisting lines contaminating the next measurement. This is careful, correct use
of a genuinely stateful API.
**ALTERNATIVE**: none better for the persisting-L2 mechanism-attribution goal — this is the
intended tool, used correctly (with the one real historical bug already fixed and documented).

### `run_conc()` — line 1536
**WHAT**: the §10 (not §11) concurrent measurement — essentially `run_warm_conc` without the
persist-window/skip-flush options, used for the core rho_confirm interference delta.
**API CHOICE**: same stream/go-flag/stop-flag pattern as `run_warm_conc`, duplicated rather than
calling it with persist_bytes=0 — a code-duplication point, not an API-choice difference (both use
identical mechanisms).
**ALTERNATIVE**: `run_warm_conc(rig, rig.stressor, /*skip_flush=*/false, &gate, 0, 1.0f)` could
likely replace this function's body outright, reducing the file's duplicate-logic count (flagged
separately as C8 in the earlier audit) — again a simplification opportunity, not a different API.

### `k_concurrent_hops()` — line 1605
**WHAT**: the per-hop (not per-round) concurrent probe used by `measure_eviction_rate` — identical
shape to `k_partition_hops`, now gated on `go_flag` for use alongside a concurrent stressor.
**API CHOICE**: same `clk_dep`/`ldcg` per-hop pattern as `k_partition_hops`/`k_chase`.
**ALTERNATIVE**: none better.

### `kmeans2()` (forward-declared here, defined in §13) — line 1622
See the §13 entry below for the actual implementation.

### `EvictPoint` struct — line 1624

### `measure_eviction_rate()` — line 1631
**WHAT**: the single most-called function in the whole S11.4b sweep — warms the victim, launches
a concurrent stressor + per-hop probe, computes p50 and the fraction of hops above a threshold
(either the nominal `(l2+hbm)/2` or a clock-normalized override).
**API CHOICE**: the file's own comment is unusually explicit and important here — it explains and
rejects *three* alternative criteria for "did this hop get evicted": p50 midpoint (rejected: the
cliff region is genuinely bimodal, so the median's exact value is sensitive to a PLRU coin-flip and
not monotone in stressor size); k-means on raw latencies (rejected: on a clean L2-only run, k-means
splits noise into two near clusters and reports a spurious ~50% "eviction" because the upper noise
cluster is always closer to the HBM centroid than the lower one); and threshold 0.50 or 0.02
(rejected as either too late — finds the halfway point, not the onset — or too early — inside the
PLRU noise floor). The chosen criterion, a fixed eviction-rate threshold of 0.10 against a
clock-normalized cycle threshold, is a documented, reasoned choice among explicitly-considered
alternatives — one of the better-justified API/methodology decisions in the file.
**ALTERNATIVE**: for the stated goal, the one gap already flagged in the earlier W50 audit (B6)
stands: this threshold's own floor-null control fails (reads 0.16–0.20, above the stated 0.10
bound) in every one of the 26 cluster runs that used it — meaning the threshold choice is well-
reasoned *in the abstract*, but its assumed noise floor doesn't hold on the actual hardware this
file was run on. That's a calibration gap, not a wrong choice of API or statistic.

### `evict_csv_open()` / `evict_csv_rows()` — lines 1698/1708
**WHAT**: hand-rolled CSV writer for `evict_curve.csv`, with `#`-prefixed header-comment metadata
(cal clock, l2/hbm latency, threshold, partition centroids) followed by a `label,stressor_mb,hop,
lat_cyc_raw,clock_raw,lat_cyc_adj` row format.
**API CHOICE**: plain `fopen`/`fprintf`, same reasoning as the calibration JSON writer — a flat,
simple tabular format doesn't need a CSV library. `lat_cyc_adj = lat_cyc_raw * (cal/clock_raw)` is
computed and stored *per row*, not deferred to the analyzer — a defensible choice (keeps the raw
value auditable alongside the adjustment factor used) at the cost of a slightly larger file than
storing just the raw value plus one clock_raw-per-point value.
**ALTERNATIVE**: none better for this file's own direct writer; `analyze_curve.py` (the actual
consumer, not part of this file) re-derives thresholds from the header comments rather than
trusting `lat_cyc_adj` for its own threshold math in places — consistent, not contradictory.

### `BSResult` struct + `run_binary_search()` — lines 1725/1732
**WHAT**: a reusable 6-step bisection (used by `pressure_sweep`, §11.4c) to find the W_interference
stressor size, structurally identical to the inline bisection logic inside `rho_confirm`'s own
S11.4b section but *not* shared code with it — the file's own comment says explicitly "The two
must be kept in sync by hand," a real, named maintenance risk (duplicate logic, flagged as C8 in
the earlier audit).
**API CHOICE**: no new API here — the same `measure_eviction_rate` call, now inside a generic
bisection loop.
**ALTERNATIVE**: factor the bisection logic into one function parameterized by rig/thresholds/
output verdicts, called from both `pressure_sweep` and `rho_confirm`'s inline version — purely a
maintainability fix, not an API swap.

### `pressure_sweep()` — line 1774
**WHAT**: the §11.4c "prereg_2_1b" experiment — sweeps a *background* pressure level (0–40 MiB),
preconditions with `k_pressure` on its own stream, then re-runs the full warm+S11.3+binary-search
pipeline at each level, classifying each as `S11.3_FAIL`/`CENSORED`/`ABORTED`/`VALID`.
**API CHOICE, `cudaStreamCreate`/`cudaStreamSynchronize`/`cudaStreamDestroy` for the
preconditioning stream, specifically *not* `cudaDeviceSynchronize`**: the file's comment is
explicit that this is "finite... the caller synchronises on its own stream only, never
cudaDeviceSynchronize" — correct, because a `cudaDeviceSynchronize()` here would also wait on
unrelated, possibly still-in-flight work on other streams, defeating the point of giving the
preconditioning kernel its own stream in the first place.
**ALTERNATIVE**: none better for this isolated-background-pressure design.

### `rho_confirm()` — line 1852
**WHAT**: the largest function in the file (~500 lines) — orchestrates every §10/§11 arm in
sequence: solo/concurrent rho delta, warm baseline + null control + partition-bias check, the
stressor-size sweep (§11.4), the S11.4b binary search (the actual W50 computation, inline, not
via `run_binary_search`), the pressure sweep (if requested), the green-context disjoint-SM arm
(§11.5), and the persisting-L2 mechanism arms (§12).
**API CHOICE**: this function is where almost every other function above gets called in sequence
— no new primitive API is introduced here that hasn't already been covered; it is the integration
point. The one thing worth flagging at this level: the inline S11.4b bisection logic here is the
*other* copy of the logic duplicated in `run_binary_search` (see that entry above) — the two were
not meant to diverge, and nothing enforces that they don't.
**ALTERNATIVE**: splitting this into smaller named functions (one per S11.x arm) would make the
duplication with `run_binary_search` mechanically preventable (shared code instead of
hand-synchronized copies) — a structural, not an API, recommendation.

---

## §11 Model

### `model()` — line 2371
**WHAT**: a simplified Little's-Law-style model: `f_mid` (fraction of hops in the "mid" partition,
from the bimodal split if available, else a 0.5 fallback), `sf` (a hardcoded sector factor of
0.25), `stressor_share = 1 - f_mid`.
**API CHOICE**: no device API here — pure host-side arithmetic and a `part_assumed` flag (the
file's own "F8" changelog entry) that records when the 0.5 fallback was used instead of a measured
split, so downstream consumers can tell a modeled assumption from a measured one.
**ALTERNATIVE**: n/a — this is a modeling/statistics choice, not an API choice; the one honest gap
is `predicted_delta`, declared and explicitly left as `0.0 // placeholder — populated by fit in
paper`, suppressed with `(void)predicted_delta;` to silence the unused-variable warning rather than
removing the variable — dead code kept deliberately as a marker for future work (D-01/C2 in the
earlier audit).

---

## §12 Final report

### `final_report()` — line 2407
**WHAT**: prints every collected verdict, counts FAIL/WARN, writes `"complete": true` to the
calibration JSON via `cal_close()`.
**API CHOICE**: no new API — `cal_close()` is the same hand-rolled JSON writer as earlier, now
called with `complete=true` as the very last calibration write of a successful run.
**ALTERNATIVE**: n/a.

---

## §13 rev12 additions (Elvinger replication, mechanism attribution, ambient load)

### `median_of()` — line 2433
**WHAT**: sorts a copy of the input vector, returns the middle element.
**API CHOICE**: `std::sort` + index, same reasoning as `Stat::compute` — small in-memory vectors,
exact median wanted, no streaming concern.

### `k_elvinger_copy()` / `k_elvinger_copy_vec()` — lines 2447/2459
**WHAT**: a grid-stride `out[i] = in[i]` copy loop (the `_vec` variant does it as `float4`s, 4
elements per transaction), repeated `num_itr` times, checking a `stop_flag` each outer iteration —
explicitly a near-verbatim port of an external benchmark kernel (Elvinger/gpu-util-interference's
`copy_kernel`), with the file's comment careful to say exactly what was added (the stop-flag check)
versus what's original to the source being replicated.
**API CHOICE, `float4` in the `_vec` variant**: a 16-byte vectorized load/store instead of four
separate 4-byte ones — halves or quarters the instruction count for the same byte volume, which is
the entire point of a bandwidth-oriented *copy* stressor (unlike the latency-chase kernels
elsewhere in the file, which need one dependent load at a time and could never use `float4` without
destroying the thing they're measuring).
**ALTERNATIVE**: none better for a pure-bandwidth streaming-copy stressor — `float4` is the
textbook right tool here, in direct contrast to every latency-chase kernel in this same file, where
it would be the wrong tool.

### `ElvingerStressor` struct + `make_elvinger_stressor()`/`free_elvinger_stressor()` — lines
2470/2478/2490
**WHAT**: allocates/frees the two buffers (`d_in`, `d_out`) the copy-stressor kernels need.
**API CHOICE**: `cudaMalloc` + `cudaMemset` (not a real data pattern — just `1`/`0` fill), since
the copy kernels' purpose is pressure/bandwidth, not correctness-checked data movement; the actual
byte *values* copied are irrelevant to the measurement.
**ALTERNATIVE**: none better.

### `init_copy_stop()` — line 2499
**WHAT**: lazily allocates one more `cudaHostAllocMapped` stop flag, specifically for the
Elvinger-copy stressor's own stop signal, separate from `Rig::d_stop`.
**API CHOICE**: same mapped-pinned-memory pattern as `init_go_flag`/`Rig::d_stop` — a third,
independent instance of the identical idiom rather than a shared/reusable one.
**ALTERNATIVE**: a single generic "mapped stop flag" allocator function, called with a different
backing pointer each time, would remove the duplication across `init_go_flag`, `Rig::d_stop`, and
`init_copy_stop` — a code-organization observation, not a different underlying API.

### `FUSED_THREADS` constant + `k_fused_warm_chase()` — lines 2512/2515
**WHAT**: warms a victim (parallel across all `FUSED_THREADS` threads, `ld.global.ca`) and then
times the chase (single thread) — both phases *inside one kernel launch*, separated by
`__syncthreads()`, so there is no kernel-boundary/host-round-trip gap between warm and time.
**API CHOICE, `__syncthreads()`**: the correct, and only, way to guarantee every thread's warm
loads have *issued* before thread 0 proceeds to the timed phase within the same kernel — this is
exactly what a block-wide barrier is for, and the comment is honest about what it does and doesn't
guarantee (loads issued, not necessarily globally completed — L2 residency still depends on the
loads actually landing, which `__syncthreads()` alone cannot force, only issuance ordering).
**ALTERNATIVE**: none better for fusing warm+time into a single launch — this is a legitimate,
correctly-reasoned technique for removing a kernel-boundary gap that the split `k_warm`+`k_victim`
two-launch approach (used everywhere else in the file) cannot avoid.

### `run_fused_warm()` — line 2548
**WHAT**: the host-side driver for `k_fused_warm_chase`, with an `S_FUSED.1` verdict mirroring
`run_warm`'s `S11.3` check.
**API CHOICE**: `cudaStreamSynchronize(s)` where `s` may be `nullptr` (the default/legacy stream)
— `cudaStreamSynchronize(nullptr)` is explicitly valid and equivalent to `cudaDeviceSynchronize()`
only in the narrower sense of waiting on the default stream specifically, which is what's wanted
here when no stream is passed.
**ALTERNATIVE**: none better.

### `run_victim_vs_copy()` — line 2581
**WHAT**: the generic driver mirroring `run_warm_conc`, but for the Elvinger copy-stressor instead
of the chase-based stressor, with `fused`/`vec`/persist-window options.
**API CHOICE**: same `cudaStreamAttributeAccessPolicyWindow` persisting-L2 mechanism as
`run_warm_conc` — reused correctly for a different stressor type, same ordering discipline (window
set before warm, reset-then-drop-then-release on teardown).
**ALTERNATIVE**: none better; this function and `run_warm_conc` are close enough in shape that a
shared template (stressor-launch callback + the rest identical) could unify them — again a
structure, not an API, observation.

### `kmeans2()` (actual definition) — line 2643
**WHAT**: a from-scratch, k=2-only 1-D k-means: seed centroids at the min/max of the data, iterate
assign-then-recompute up to 50 times, converge-check with a `1e-6` tolerance, swap so `c0 < c1`.
**API CHOICE**: deliberately simpler than `partition_probe`'s adaptive k-means (fixed k=2, no
histogram-peak-counting) — the file's own comment says this is "Copied from partition_probe's
logic; partition_probe is not modified," i.e. an intentionally separate, simplified copy for the
places (ambient-load classification, §13's mechanism-attribution partition check) that only ever
need a 2-way split.
**ALTERNATIVE**: for the stated goal, having *two* different k-means implementations in one file
(adaptive-k in `partition_probe`, fixed-k=2 here) for what is conceptually the same "split hop
latencies into near/far" question is a consistency risk — a single implementation parameterized by
k (fixed 2 by default, adaptive only where explicitly asked for) would remove the chance of the two
diverging in behavior on edge cases (e.g. degenerate/empty clusters) without anyone noticing.

### `bw_sample_gbps()` — line 2664
**WHAT**: a return-a-value variant of `bandwidth()`'s logic, used repeatedly inside
`ambient_interference_measurement()`'s windowed sampling loop.
**API CHOICE**: identical `k_bw` + chrono timing as `bandwidth()`, duplicated rather than having
`bandwidth()` call this and just print its result — minor duplication, not a different API choice.
**ALTERNATIVE**: `bandwidth()` could be rewritten as a thin wrapper around `bw_sample_gbps()` plus
the `cal_f64`/printf side effects, removing the duplicate kernel-launch-and-time logic.

### `elvinger_figure3_replication()` — line 2689
**WHAT**: the full green-context-gated replication of Elvinger et al.'s Figure 3: baseline (10
solo runs, fused and split modes), then a sweep of copy-stressor sizes, computing slowdown ratios
against the spec's predicted bands.
**API CHOICE**: `CK(cudaFuncSetCacheConfig(k_elvinger_copy, cudaFuncCachePreferShared))` — a hint
to the driver to favor shared-memory capacity over L1 cache capacity for this specific kernel's
executions, on architectures where that tradeoff is configurable. On Hopper specifically, this
hint is effectively a no-op/deprecated (the L1/shared split is unified and largely
runtime-configurable per-launch via `cudaFuncAttributePreferredSharedMemoryCarveout` instead) — a
holdover from an older-architecture idiom that doesn't do what it might appear to on this file's
actual target GPU.
**ALTERNATIVE**: for Hopper specifically, `cudaFuncSetAttribute(k_elvinger_copy,
cudaFuncAttributePreferredSharedMemoryCarveout, <percent>)` is the architecturally current
equivalent, if this tuning is actually wanted; as written, the call is likely inert on the target
hardware.

### `s12_extended_mechanism()` — line 2757
**WHAT**: the green-context-gated §13-D mechanism-attribution arms — baseline, unpinned/pinned/
half-pinned copy stressor, a deliberately-tiny "null arm" (0.02×L2, pinned) to detect a budget
confound, and a "strong" 2×L2 vectorized arm.
**API CHOICE**: reuses `run_victim_vs_copy` and the same persisting-L2 window mechanism throughout
— no new API, just a structured battery of arms over the existing primitives. The "null arm"
design (a stressor too small to plausibly interfere, run *with* the persist budget raised) is a
genuinely good methodological control: if *that* arm alone shows a latency change versus true
baseline, the persist-budget change itself — not the stressor — is affecting the victim, which
would otherwise be invisible as a confound in the other arms' results.
**ALTERNATIVE**: none better — this is sound experimental design using the already-correct
underlying API.

### `g_amb_l2`/`g_amb_hbm`/`g_amb_frac` + `ambient_interference_measurement()` — lines 2852/2858
**WHAT**: 200 solo fused-warm trials across 10 windows, each window also sampling bandwidth and SM
clock, then k-means-classifying the 200 p50s into an L2-hit cluster and an HBM-miss cluster — used
as a *fallback* latency reference when the ladder's own l2/hbm separation is poor (e.g. a loaded
cluster node).
**API CHOICE**: this function is the reason `kmeans2()` exists as a simple, fixed-k=2 tool
separate from `partition_probe`'s adaptive version — classifying 200 scalar p50s into "which
latency regime was this trial in" is exactly the well-behaved, always-two-cluster case the simple
version is suited for.
**ALTERNATIVE**: none better for this specific classification task.

### `measure_hbm_latency()` — line 2950
**WHAT**: a cold (flushed, unwarmed), single-pass, 2048-round chase over a 2×L2-sized buffer —
every hop a guaranteed first-touch HBM miss, giving the file's `hbm_lat` reference value.
**API CHOICE**: explicitly a *single* launch, no repeat — the file's own comment states why: "a
second rep from the same start would re-walk lines the first rep loaded," i.e. a second pass would
measure L2 hits (from the first pass's own residency), not HBM misses, defeating the entire purpose
of the function. A correct, non-obvious piece of experimental hygiene.
**ALTERNATIVE**: none better — repeating this measurement for more samples would require either a
fresh buffer each time (cost: another `chase_fill`+`cudaFree` per sample) or accepting
contamination; the file's choice (one clean sample) is defensible for a single calibration
reference value.

### `load_cal_input()` — line 2970
**WHAT**: `--cal-input <path>` support — reads a prior run's calibration JSON back in, specifically
pulling out `l2_lat_cyc`/`hbm_lat_cyc` via a hand-rolled `std::string::find` + `sscanf` parse.
**API CHOICE**: a minimal, format-specific text scan rather than parsing the file as actual JSON —
consistent with the file's general "no JSON library" stance, but notably more fragile *here* than
in the writer: this parser assumes the exact `"key": value` spacing `cal_f64` itself produces, and
would silently fail (return `false`, correctly exits via the caller) on any JSON produced by a
different tool with different whitespace. Acceptable because the only producer this file ever
reads back is itself.
**ALTERNATIVE**: none better given the self-consistent producer/consumer relationship — a real
JSON parser would only earn its cost if this ever needed to read calibration files from other
tools.

---

## `main()` — line 2994

**WHAT**: argument parsing (`--cal`, `--output-prefix`, `--victim-mb`, `--no-ladder`,
`--pressure-sweep`, `--cal-input`, `--smem`, `--node4`), topology + calibration setup, then runs
every major section in sequence (DCE probe, ladder, ambient probe, latency-reference reconciliation,
partition probe, bandwidth, census, optional smem ladder, dispatch surface, green section,
rho_confirm, model, final report, then the §13 additions).

**API CHOICE, `cudaSetDeviceFlags(cudaDeviceMapHost)` before `cudaSetDevice(0)`**: this call
*must* precede context creation (the file's own comment is explicit about this) — it's what makes
every later `cudaHostAlloc(..., cudaHostAllocMapped)` call in the file actually produce a
device-visible pointer via `cudaHostGetDevicePointer`; without it, those calls would still succeed
but the mapped pointers would be meaningless. This is the single flag that every mapped-memory
busy-poll pattern in the file (`init_go_flag`, `Rig::d_stop`, `init_copy_stop`) silently depends on.

**API CHOICE, `cudaSetDevice(0)` — hardcoded device index, not `CUDA_VISIBLE_DEVICES`-relative
selection logic**: correct for this file's actual deployment model (one GPU exposed per job via
`CUDA_VISIBLE_DEVICES=$GPU` set by the *caller*, confirmed by `README_W50_PROVENANCE.md` and the
run scripts — so "device 0" from this process's point of view is whichever physical GPU the
launcher assigned), not a bug, but worth stating plainly since a reader unfamiliar with that
convention could otherwise take it for "always uses the first GPU on the box" (which, as deployed,
it functionally is, by construction of the launch wrapper, not by anything in this file).

**For the stated goal overall**: the one thing touching nearly everything in this file that most
limits what it can actually prove is the `chase_fill`/`make_rig` reliance on plain `cudaMalloc`
everywhere a buffer's physical placement matters to the question being asked (every victim/
stressor/flush buffer in the file, with zero placement control or visibility). **No specific
replacement API is asserted here** (see the withdrawn `cuMemCreate` claim above) — only that this
is a real, named gap: this file infers partition structure from latency and has no way to check
whether the allocator's own choices are confounding that inference. Closing it needs someone to
first verify, against the actual driver/hardware, which API (if any) gives real placement control
on this GPU, before recommending one.
