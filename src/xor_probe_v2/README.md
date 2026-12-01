# xor_probe_v2 — stage 1

Multi-axis verification of the H100 L2/DRAM NUMA address hash. New work tree; does not modify
`simplestupidtests/xor_probe.cu`, `xor_probe_working.cu`, or anything under
`interference/formal/h100_verify/`.

Written and reviewed without nvcc/cuda.h on this machine — **not compiled here**. Nothing has run
on a GPU. The commands below are for you to run on gpu02; this stops after them per the task's own
checkpoint ("compile, SASS check, smoke test, then show me before continuing").

## Diff vs the two existing local reconstructions (why v2 exists)

`xor_probe.cu` (the file open in your IDE) and `xor_probe_working.cu` disagree on flush ordering,
and `xor_probe_working.cu`'s warm pass always runs (the `!cold &&` guard is lost), so it can't
produce a cold sample at all; its flush loop also doesn't force load completion before the timed
pass starts. Neither reproduces the recorded 11-cycle gap or 0.797 pair rule. This matches the
task's own diagnosis: v1's method (warm-local, diluted cold chase, majority-vote page label) can't
see the ~175-cycle NUMA gap by construction, independent of which reconstruction is "right."

## Build

```
cd src/xor_probe_v2   # was simplestupidtests/xor_probe_v2 before the 2026-10-27 repo restructure
nvcc -O2 -arch=sm_90 -std=c++17 xor_probe_v2.cu -o xor_probe_v2 -lcuda
```
(`-lnvidia-ml` was dropped: nothing in this file calls NVML, and linking it was dead weight from an
earlier draft.)

No `-rdc`, no dynamic parallelism — same house rule as the rest of the repo (a loaded CDP module
adds 2 shared SMs to every green context on 9.x; irrelevant to this binary today, kept for
consistency if green contexts are ever added here).

## SASS check (run on the cluster, report the output back)

```
cuobjdump -sass ./xor_probe_v2 | grep -E 'LDG\.E' | sort | uniq -c
```
The task requires confirming the timed loads are `LDG.E.STRONG.GPU` (or whatever ld.global.cg
actually lowers to on sm_90) and not hoisted or merged. PTX `ld.global.cg` does not guarantee a
specific SASS opcode — report the actual counts, don't assume.

## Smoke test (run this, show me the output before continuing to the full matrix)

```
./xor_probe_v2 --outdir /tmp/xor_v2_smoke --sms 0,64 --chunks 4 --windows-per-chunk 1 --lines 2 \
  --axis cold --load 0 --reps 3 --seed 1
./xor_probe_v2 --outdir /tmp/xor_v2_smoke --sms 0,64 --chunks 4 --windows-per-chunk 1 --lines 2 \
  --axis twosm --warm-sms 0,64 --warm-op ca --load 0 --reps 3 --seed 1
python3 analyze_xor.py --outdir /tmp/xor_v2_smoke/analysis /tmp/xor_v2_smoke/cold_*/ /tmp/xor_v2_smoke/twosm_*/
cat /tmp/xor_v2_smoke/analysis/summary.md
```
`--warm-sms` is now required for `twosm` — see "Blocker fix round" item 5 below.

## Full stage-1 matrix

```
bash run_matrix.sh <CUDA_VISIBLE_DEVICES-index>
python3 analyze_xor.py --outdir results/analysis results/*/
```

## Assumptions and things I could not verify locally

- **cuMemCreate / cuMemAddressReserve / cuMemMap / cuMemSetAccess / cuMemGetAllocationGranularity**:
  these are documented CUDA driver-API calls (stable since CUDA 10.2, used for virtual-memory
  management), and the field names I used (`CUmemAllocationProp`, `CUmemAccessDesc`,
  `CU_MEM_ALLOC_GRANULARITY_RECOMMENDED`, `CU_MEM_ACCESS_FLAGS_PROT_READWRITE`) match the public
  CUDA 12.x driver API docs from memory. I have **not** grepped the cluster's actual
  `/usr/local/cuda/include/cuda.h` for CUDA 12.8 specifically. Before compiling, run:
  ```
  grep -n "cuMemCreate\|cuMemAddressReserve\|cuMemMap\|cuMemSetAccess\|cuMemGetAllocationGranularity\|CUmemAllocationProp\|CUmemAccessDesc" /usr/local/cuda/include/cuda.h
  ```
  and tell me if any name or struct field differs. If `cuMemGetAllocationGranularity` reports
  something other than 2 MiB on this GPU/driver, the VA==PA low-bit argument the whole allocator is
  built on does not hold — the code prints a warning in that case but still runs; don't trust the
  hash fit if you see that warning.
- **`CUmemLocationType` vs `CUmemLocation`**: some CUDA driver-API minor versions renamed or
  restructured this struct. If the compile fails on `prop.location.type`/`prop.location.id`, grep
  the header for `CUmemLocation` and tell me the actual field layout.
- **GPU UUID formatting**: `cudaDeviceProp::uuid.bytes` is used to build a `GPU-xxxxxxxx-...` string
  by hand (no `nvmlDeviceGetUUID` call, to avoid an NVML dependency for something this simple).
  Formatting matches nvidia-smi's usual UUID shape but I have not checked a real one against it.
- **`discard.global.L2`**: not used in this file (stage 1 doesn't need per-line eviction — the
  128 MB flush is the eviction mechanism, same as v1). It's reserved for stage 2's `evict` axis if
  a more targeted eviction turns out to be needed there.
- **Runtime estimate** (`main`'s printed "estimated wall time") is a rough ballpark on the 128 MB
  flush dominating each launch, not a measurement. If the smoke test's actual wall time is wildly
  different, tell me and I'll recalibrate the estimate formula before the full matrix runs.
- **TSV column overload for the `chase` axis**: the fixed row schema
  (`run_id axis gpu_uuid chunk window page4k line sm warm_sm rep load_level cycles ran`) has no
  natural slot for "hop count." `chase` rows set `chunk=window=-1`, put the chase page index in
  `page4k`, and put the hop count in `line`. This is documented here and in the kernel comment, not
  silently done.
- **`ctrl_double` and `ctrl_tlb` row ordering**: these controls need "first vs second load" and
  "first touch this rep" respectively, and the schema has no sequence column. The convention used
  (and documented in the `.cu` file at `run_controls`): rows are written in actual measurement
  order, so `ctrl_double` emits (first, second) pairs consecutively, and `ctrl_tlb`'s first row for
  a given (chunk, sm, rep) in file order is that chunk's first touch. The analyzer relies on this
  file-order convention; don't reorder `data.tsv` before analyzing it.
- **`twosm` auto-pick of the opposite-side warmer**: implemented as a quick cold-style probe over
  the first 2 chunks, sampling every 8th SM and picking whichever candidate's mean differs most
  from SM 0's. This is a heuristic, not a calibrated classifier — if stage 1's `cold` axis later
  shows a cleaner two-cluster split, consider rerunning `twosm` with `--warm-sms` set explicitly
  from that result instead of the auto-pick.
- **Load hog block count**: `--load 50` launches `nsm/2` 256-thread blocks, `--load 100` launches
  `nsm` blocks. Not verified against actual achieved utilization beyond the iteration counter it
  prints; the spec also asks to "verify [the probe] leaves room... on every SM" — that's the `ran`
  flag in the output, not a separate check I added.
- **`meta.json`'s `source_sha256` field**: left as a placeholder (`"see_run_matrix_log"`) because
  this binary doesn't read its own source file at runtime. If you want a real hash in the JSON,
  compute it at build time and bake it in with `-DSRC_SHA256=\"$(sha256sum xor_probe_v2.cu | cut -d' ' -f1)\"`
  and I'll wire that in — flag it if you want this before the smoke test.
- **Stage-2 axes** (`fabric`, `contend`, `evict`, `bw`, `write`): recognized on the CLI but exit 2.
  Not implemented, per the task's own order of work (stage 2 needs `hash.json` from this stage's
  analyzer, and needs your sign-off on stage 1 first).

## Files

- `xor_probe_v2.cu` — the experiment binary (stage 1: cold, twosm, atomic, chase + controls + the
  round-3 "does this thing lie to us" audit's discriminants).
- `analyze_xor.py` — numpy-only analyzer (GMM/2-means, rank-1 GF(2) fit, GF(2) hash fit with
  held-out prediction, cross-axis checks, load invariance, `summary.md` + `hash.json` +
  `sm_side.tsv`).
- `run_matrix.sh` — axis x load x rep loop with `flock`, nvidia-smi before/after, `attempts.tsv`,
  gated on `check_sass.sh`.
- `check_sass.sh` — standalone GATE_SASS (survival) + GATE_ORDER (ordering) checker.
- `test_analyzer.py` — L11's four required tests. **Run and passing as of this round**, see below.
- `smside_census.h` / `smside_census.cu` — standalone + header-callable SM-census tool.

## Round 3: "does this thing lie to us" audit

Two prior runs reported constant-2.0-cycle data as real, and the analyzer passed A2/A3 on it. This
round rebuilds the sink/timing mechanism a second time (round 2's `__shared__` dead-branch trick
addressed survival only, not ordering — see `timed_ldcg`'s DECISION block in the file), adds a
14th TSV column (`smid_actual`, schema v2, breaking), and implements most of the lie catalog's
discriminants. **I have no GPU/nvcc in this environment.** Everything below that says "run" was run;
everything that needed a GPU was written but could not be executed, and is marked as such — I am
not claiming a confirmation that didn't happen (per the task's own `CONFIRMED BY: PENDING` rule).

### What was actually run and its output

```
$ python3 test_analyzer.py
=== Test 1: constant data (all 2.0 cycles) -> every gate FAIL/DEGENERATE ===
[PASS] constant data flagged DEGENERATE  (degenerate_axes=[{'axis': 'cold', 'std': 0.0, 'median': 2.0, 'n': 80}])
[PASS] GATE_FLOOR also independently catches it (all below 20 cyc)  (gate_floor={'checked': 80, 'below_floor': 80, 'min_cycles': 2.0})

=== Test 2: planted truth -> recovers exactly ===
[PASS] rank-1 mismatch rate is 0, sides 2/2, held-out hash accuracy == 1.0

=== Test 3: shuffled labels null -> A3 accuracy must drop to ~0.5 ===
[PASS] shuffled-label accuracy near chance (acc=0.562)
[PASS] shuffled-label mismatch rate NOT ~0 (rate=0.3594)

=== Test 4: GPC-like split that is NOT the side split -> must not report a pass ===
[PASS] rank-1 correctly recovers the GPC structure that IS there, without falsely
       claiming it validates the home(page) hash that ISN'T there

ALL CHECKS PASSED
```
Test 3's first implementation attempt **failed** (not shown as a false pass — see the comment left
in `test_analyzer.py`): permuting each SM's fixed side bit independently still yields a perfectly
valid rank-1 structure (`home(page) ^ any_fixed_per_SM_bit` is still rank-1, just relabeled), so
accuracy stayed at 1.0 and the test's own PASS/FAIL check correctly flagged that as wrong. The real
null test permutes each SM's column of labels across pages independently, which breaks row
consistency — no single `home(page)` can then explain every SM's column. Fixed and re-run; shown
above.

### What was written but NOT run (no GPU here)

- `nvcc -O3 -arch=sm_90 -lcuda -o xor_probe_v2 xor_probe_v2.cu` — not compiled. Everything in this
  file is a strong static read, not a proof. The combined-asm `timed_ldcg`/`timed_atom_add0`
  primitives (option (iv) from the audit) are the strongest idiom I can write without SASS
  feedback; they are explicitly marked `CONFIRMED BY: PENDING GATE_ORDER` in their own comments.
- `check_sass.sh xor_probe_v2` — written, not run. Its GATE_ORDER check is a text-pattern heuristic
  (first-two-`CS2R`, register-name grep for a consumer) — it can false-negative on a real
  dependency the regex doesn't recognize, and it cannot prove a hardware guarantee, only that the
  SASS text has the right shape. Treat a pass as supporting evidence, not proof.
- A real smoke run with the calibration table + LIES table — not run. `print_calibration_table`,
  `run_ctrl_l1`, `check_drift_spread`, `check_foreign_pids`, and `print_lies_table` are implemented
  and wired into `main()`, but none has ever executed.

### Lie catalog coverage

| item | implemented | run | notes |
|---|---|---|---|
| L1 DCE | sink rewrite (§2 option iii: unconditional accumulate-and-store) | no | `check_sass.sh` |
| L2 reorder | `timed_ldcg`/`timed_atom_add0` (§2 option iv: combined asm block) | no | ordering unverified |
| L3 flush fake | `GATE_COLD_FLOOR` (exists, kept), `CTRL_DOUBLE` (exists) | no | |
| L4 L1-posing-as-L2 | `k_ctrl_l1`, printed in the calibration table | no | new this round |
| L5 pointer fetch in window | address indexing precedes `t0` by construction; `check_sass.sh` asserts the address LDG precedes the first CS2R | no | |
| L6 TLB miss in window | virgin-line pool (real cold TLB, not relabeled warm) | no | from the prior round |
| L7 wrong SM | `smid_actual` column + `read_and_check_smid` + analyzer's `check_l7_smid` | **yes (logic path exercised via test_analyzer's synthetic rows, which always match)** | needs real hardware to exercise a true mismatch |
| L8 prefetch/neighbor | line order already shuffled per rep; no automated position-vs-noise scoring added | no | **gap — see below** |
| L9 clock drift / foreign PID | `k_clock_drift`, `check_drift_spread`, `check_foreign_pids` | no | new this round |
| L10 replication across samples | true by construction (one shuffled pass per flush); no runtime assertion added beyond the design itself | no | **gap — see below** |
| L11 analyzer lies | `test_analyzer.py`, 4/4 tests | **yes, shown above** | the one thing I could fully execute |
| L12 overfitting | `hash_fit`'s existing train/test split + DGNA nonlinear form comparison (added this round) | no | logic exercised in test_analyzer's Test 2 |
| L13 order effects (ABBA) | **not implemented** | no | see gap below |

### Explicit gaps (what's not done, and the blind spot each leaves)

- **L13 (ABBA forward/reverse sweep) is not implemented.** Running the SM sweep forward then
  reverse and diffing per-SM labels needs an orchestration change to every `run_axis_*` function
  (parameterizing sweep direction) that I didn't have room for this round. Blind spot: a stateful
  leak between measurements (e.g. incomplete flush eviction building up, or thermal drift
  correlated with sweep position) would not be caught.
- **L8's position-vs-noise scoring is not automated.** The line order is already randomized and
  seeded per rep (so drift cancels on average), but nothing explicitly computes "does position 0
  differ from positions 1-3 by more than noise" the way the spec asks. Blind spot: a small,
  consistent prefetch/sector-neighbor effect could sit undetected in the noise floor.
- **L10 has no runtime assertion, only a design argument.** The claim "no line is timed twice
  between flushes on the cold axis" is true because each flush is followed by exactly one shuffled
  pass over the deduplicated grid — but nothing *checks* this at runtime (e.g. a duplicate-detector
  over the per-launch address list). Blind spot: a future edit to the grid-building or shuffling
  code could silently violate this with no discriminant to catch it.
- **`check_sass.sh`'s GATE_ORDER is a heuristic**, explicitly flagged above — it greps for a
  register name reused after a load, which can miss a real dependency expressed differently in
  SASS (e.g. through a different addressing mode) or pass on a coincidental reuse of the same
  register name for an unrelated value. It is the best I can do with text tools and no SASS from a
  real compile to calibrate against.
- **Hamilton-style comments were applied to the decisions the lie catalog itself calls out**
  (sink mechanism, timing ordering, flush design, L1 bypass, clock source) **but not to every
  core decision in the file** (the `cuMem*` allocation choice, the pin+claim gate's exact shape,
  `--ctrl-lines`/`--chunks` defaults, the 2-means vs EM choice in the analyzer). Hostile-reviewer
  test: a reviewer would likely ask why `cuMemCreate` over `cudaMalloc` isn't given the full
  DECISION/MEASURES/ALTERNATIVES treatment — it has a WHY comment from an earlier round, but not
  this round's stricter schema. Flagging rather than silently calling it done.

### Things I'd do differently

1. **The combined-asm timing primitive is still a bet, not a measurement.** If `GATE_ORDER` fails
   on the cluster, the next escalation (already noted in `timed_ldcg`'s comment) is folding the
   address load (`addrs[i]`) into the same asm block too, so there's truly nothing left outside the
   one opaque instruction sequence for ptxas to reorder around. I'd rather have built that version
   first and fallen back to the simpler one only if it compiled cleaner, instead of the reverse.
2. **The TSV schema has now broken twice in two rounds** (ctrl_tlb's semantics changed, then
   `smid_actual` was added). A versioned, self-describing format (e.g. a one-line JSON header per
   file, or just a `schema_version` column) would have let the analyzer detect and reject a
   mismatched file with a clear message instead of `load_run`'s bare `assert`. I'd switch to that
   before stage 2 adds more columns.
3. **`check_sass.sh`'s text-pattern GATE_ORDER is the weakest link in the whole audit.** A
   `cuobjdump -sass -c` run that keeps the actual address-to-register mapping (rather than text
   grep) would be worth the extra parsing complexity if this probe becomes a long-lived tool rather
   than a one-off — `nvdisasm` or a small ELF/cubin parser could do real dataflow attribution
   instead of a register-name heuristic.
4. **I'd have asked to run `check_sass.sh` against the cluster binary before writing round 3's
   fix**, rather than fixing blind a second time. The spec's own framing ("you are not done when it
   compiles") applies to me too: I still don't know if this round's fix works, and said so instead
   of claiming it does.

## Scope-change additions (this round)

1. **`--warm-op ca|cg`** on `twosm` (default `ca`). rev17's `k_warm` comment (its own file,
   lines ~458-460) says `ld.global.cg` gives unstable L2 residency on sm_90, which is why that
   file warms with `ld.global.ca`; DGNA's text claims `.cg` and a plain load behave the same on
   H100. `twosm`'s warmer pass now takes either op explicitly, logged in `meta.json`'s `args` and
   printed to stdout at startup. Every other warm/touch pass in this file (atomic's warm, ctrl_flush's
   pre-flush warm) stays on `.cg`, unchanged — only `twosm`'s warmer varies.
2. **`sm_side.tsv`**: `analyze_xor.py` now writes `<outdir>/sm_side.tsv` (`sm`, `side`, `purity`)
   whenever the rank-1 GF(2) fit runs. `--compare-side <old sm_side.tsv>` diffs this run's side
   map against an earlier one by SM and reports the count/rate of disagreements plus the list of
   disagreeing SMs — printed in `summary.md` under "Side-map stability", never silently resolved.
3. **`smside_census.{h,cu}`**: a tiny tool that launches `n_blocks` single-thread-active blocks,
   records one `%smid` per block, and classifies each against a loaded `sm_side.tsv`, reporting
   `side0`/`side1` counts and whether both sides were hit in one launch. Built as a header
   (`census_run()`, `census_load_sm_side()`) specifically so a future green-context test can
   `#include "smside_census.h"` and call `census_run()` against each partition's own stream,
   instead of needing a second process. The standalone binary only establishes the default-stream
   baseline:
   ```
   nvcc -O2 -arch=sm_90 -std=c++17 smside_census.cu -o smside_census
   ./smside_census results/analysis/sm_side.tsv 2048
   ```
   It does not itself test green-context exclusivity — that's future work the header is shaped for,
   not something this tool claims to show yet.

Not done yet, per your scope note: stage 2 and the `--load` extension remain untouched.

## Blocker fix round (this round)

Cluster SASS (`cuobjdump -sass | grep -E 'Function|LDG'`) showed `k_flush`, `k_pin_time_loads`,
`k_pin_time_double`, and `k_pin_chase` compiling to **zero** LDG instructions, and `k_hog` with
only its `*stop` poll surviving. Root cause: `clock_dep`'s asm template never referenced its `dep`
input in the instruction text, so ptxas could prove the timestamp didn't depend on it, and from
there prove the load feeding `dep` was dead — `asm volatile` does not prevent this; it only blocks
motion/duplication of the asm instruction itself, not removal of an upstream producer whose result
is provably unread. `k_hog` had the same shape of bug for a different reason (its loop's only
observable output, `local`, never depended on the loaded value at all).

1. **Every loaded value now reaches a real store.** `clock_dep` is removed. Every timed kernel
   (`k_pin_time_loads`, `k_pin_time_double`, `k_pin_time_atomic`, `k_pin_chase`) now forces the
   loaded/atomic'd value into a `__shared__` scratch array between the start and stop `clock64`
   reads — a genuine register dependency the scheduler can't ignore, not a fake asm operand.
   `k_flush` accumulates an XOR of everything it loads and writes it once, guarded, at the end.
   `k_hog` now stores its final `idx` per thread. `k_pin_chase` also writes its final chain index
   to `out[1]` (the chase axis's `d_out` allocation grew from 1 to 2 `long long`s accordingly).
2. **`k_pin_time_atomic` got the same fix, beyond the blocker's explicit list.** It used the
   identical broken `clock_dep` idiom, so its *timing* was equally unsynchronized to the atomic's
   completion, even though the atomic itself (a real memory side effect) couldn't be DCE'd the
   same way. Flagging this since it's outside what was explicitly asked for.
3. **Build gate**: `run_matrix.sh` now runs a SASS check before anything else — `cuobjdump -sass`
   on the built binary, requiring ≥1 `LDG.E.STRONG.GPU` in each of `k_flush`, `k_pin_time_loads`,
   `k_pin_time_double`, `k_pin_chase`, `k_hog`'s SASS block, aborting otherwise. Run it by hand
   with the same logic `run_matrix.sh` uses, or just run `run_matrix.sh`, which gates on it first.
4. **Runtime sanity gate**: the binary now runs its own check at startup — flush, then time 64
   lines on one SM; if the median is under 450 cyc (below the ~550-730 cyc a real H100 DRAM miss
   should show), it prints `FLUSH/LOAD SANITY FAIL` and exits 3. This catches a stale binary or a
   future regression at runtime, not just at the one-time SASS grep.
5. **`twosm`'s auto-pick is removed.** It was itself built on the exact kernels just found broken,
   so its "opposite SM" choice couldn't be trusted. `--warm-sms` is now **required** for
   `--axis twosm` (e.g. `--warm-sms 0,64`) — run `cold` first and pick two SMs from opposite sides
   of its `sm_side.tsv`.
6. **`ctrl_tlb` now uses a real cold-TLB line, not a relabeled warm one.** The earlier version
   skipped the TLB-warm step and timed an address from the normal sample grid — but after the very
   first (sm, rep) in the whole run ever touches a chunk, that chunk's TLB entry stays resident for
   every later (sm, rep), so only run-global rep 0 was ever a genuine TLB miss. Fixed with a
   dedicated pool of lines never touched by anything else in the process (one consumed per
   (sm, rep) pair; cudaMalloc commits the page table but not the GPU's TLB cache, which only fills
   on first actual access). These rows are tagged `chunk=-2/window=-1/page4k=-1/line=-1` in the
   TSV, and `analyze_xor.py`'s `check_controls` reads that tag directly instead of inferring
   "first" from file order. Memory cost: `sms × reps × 4 KiB` — a few MB at default settings.
7. **Dropped `-lnvidia-ml`** from the build line — nothing in this file calls NVML.
8. **Fixed `ctrl_flush_fail_rate`'s classification bug** (found while smoke-testing this round, not
   in the blocker's list): it re-clustered `ctrl_flush` on its own with a forced 2-means split,
   which always carves a unimodal sample roughly in half regardless of where the values actually
   sit — so a perfectly good all-miss control read as ~50% "failure." Fixed to classify each
   `ctrl_flush` sample against the `cold` axis's own fitted near/far centroids instead.
9. **Analyzer acceptance gates now fail/block on degenerate data**, per your spec:
   - A2 requires both sides within ±2 of (total SMs)/2, not just `|s0-s1| <= 4` — a 2/0-style
     collapse now fails outright instead of passing on a technicality.
   - A2 and A3 are reported **BLOCKED** (not evaluated) unless A1 passed *and*
     `ctrl_flush_fail_rate < 0.05`.
   - Any axis present in the data with cycle stdev < 5 or median < 100 cyc triggers
     `DEGENERATE: loads likely DCE'd` and blocks every acceptance gate, not just that axis's own.
   - All three paths verified against synthetic data: a clean run passes A1/A2/A3, a run with a
     near-constant `cold` axis reports DEGENERATE and blocks everything, and a run with a collapsed
     2-SM-side split fails A2 on both the side-size and mismatch-rate conditions while A3 still
     reports (A3's gate only depends on A1 + ctrl_flush, not on A2 passing).

## Blocker fix round 2 (`s_buf` was still a dead store)

Round 1's fix (force the loaded value into `__shared__ s_buf` before the stop clock read) wasn't
actually enough: `s_buf` is never read back out of the kernel — it doesn't escape to global memory,
and no other thread reads it (only thread 0 is ever active in any of these kernels) — so ptxas can
still prove every `s_buf` write is dead and eliminate it, taking the feeding load with it. This is
the same class of bug as round 1, one layer deeper.

Fix, applied to `k_pin_time_loads`, `k_pin_time_double`, `k_pin_time_atomic`, and `k_pin_chase`:
one line after each kernel's timing loop (after `k_pin_chase`'s existing `out[1] = idx` write),
before the kernel's closing brace:
```cuda
if (threadIdx.x == blockDim.x) out[0] ^= (long long)s_buf[0];
```
This branch is always false at runtime — `threadIdx.x` ranges over `0..blockDim.x-1`, never equal
to `blockDim.x` — but `blockDim.x` is a launch-time special register, not a compile-time constant,
so ptxas cannot prove the branch unreachable the way it could prove, say, `if (0 == 1)` unreachable.
The read of `s_buf[0]` folded into a real global store (`out[0]`) is what finally makes the whole
shared-memory dependency chain observable, so it can't be removed.

`k_flush`'s guarded `if (acc == 0xdeadbeefu) sink[0] = acc;` was already safe from this specific
failure mode (it's a real conditional store to global memory, not a dead write to `__shared__`
memory that never escapes), but it's now unconditional (`sink[0] = acc;`) anyway, removing any
doubt and matching the other kernels' posture.

**Verify on the cluster** (note `-O3`, matching the request that prompted this round):
```
nvcc -O3 -arch=sm_90 -lcuda xor_probe_v2.cu -o xor_probe_v2
cuobjdump -sass xor_probe_v2 | grep -E "Function|LDG.E.STRONG"
```
Every one of `k_flush`, `k_pin_time_loads`, `k_pin_time_double`, `k_pin_chase` must show at least
one `LDG.E.STRONG.GPU` line under its `Function :` header. `k_pin_time_atomic` uses `ATOM`, not
`LDG`, for its timed operation — the grep above alone won't catch a regression there; check for an
`ATOM` line instead, or just run `run_matrix.sh`, whose `check_sass_gate` now checks both: the five
`LDG`-bearing kernels, and `k_pin_time_atomic`'s `ATOM` instruction separately. None of this has
been run; I don't have nvcc here.

## Round 4: real H100 evidence closes the loop

A real smoke run (20,951,040 rows, pre-round-4 binary) showed a non-physical cold gap (451.2 cyc
vs DGNA's ~150-200), an **inverted** `ctrl_double` (first=17, second=812 — backwards), a collapsed
132/0 side split, and a 76% `ctrl_flush_fail_rate` — and the old A1 gate (`gap >= 140`) reported
PASS on it. That pass was itself the lie: a non-physical gap means two broken measurements are
being averaged, not a wide-but-real local/remote split.

### What changed, and why (Hamilton blocks on the decisions that changed)

1. **Pointer fetch in window (L5, leading hypothesis H2).** `addrs[i]` was evaluated as a plain
   argument expression with no ordering constraint relative to `t0` — the compiler was free to let
   that LDG land inside the timed window, adding a second miss's cost to every sample. Fixed: fetch
   `a = addrs[i]` first, then read `t0` via a new `clock64_dep_ptr(a)` that's gated on a predicate
   derived from `a` itself, the same real-dependency idiom as the stop clock. Applied to
   `k_pin_time_loads`, `k_pin_time_double`, `k_pin_time_atomic`. `k_pin_chase` doesn't have this bug
   — its per-hop address comes from the previous load's own result, already a real dependency.
2. **`CTRL_DOUBLE` is now a hard pre-sweep abort** (`ctrl_double_presweep_gate`, exit code 4), run
   before `open_outputs`/the axis dispatch, not just reported after the fact by the analyzer. If
   fewer than 95% of pairs show first-second >= 200 cyc, it prints the LIES table and exits — this
   round's own evidence (first=17, second=812) is exactly the signature it's built to catch, before
   a multi-hour sweep gets wasted on data with that signature again.
3. **`seq` column (schema v3, breaking).** Items 3, 4, and L8 all turned out to need the same
   thing — a sample's position within its own launch's actual visiting order — so a real column
   was added rather than inferring it from file order a third time. `COLS` grew to 15; old files
   from rounds 1-3 are not readable by this analyzer version.
4. **A1 is now a 3-sided range gate**, not a one-sided threshold: `mu_lo in [500,680]`,
   `mu_hi in [650,820]`, `gap in [130,250]`. The old `gap >= 140` gate passed on gap=451.2; this one
   fails loudly and names which bound failed.
5. **Item 4's shift test** (`analyze_xor.check_shift_test`) rebuilds page/SM labels three ways —
   each sample's cycles paired with its own address (aligned), the previous sample's address
   (shift=-1), or the next sample's address (shift=+1) — within each `(sm, rep)` launch's own `seq`
   order. If a shifted pairing fits a cleaner rank-1 structure than the aligned one, the run is
   flagged INVALID (same severity tier as DEGENERATE/L7/GATE_FLOOR).
6. **Item 3's TLB check now runs on the cold axis itself**, not just the separate virgin-pool
   `ctrl_tlb` control: `check_tlb_cold_axis` compares the mean latency of each page's first-sampled
   line (by `seq`) against the rest, requiring `|delta| < 30 cyc`.
7. **L8's position-vs-noise is now automated** (`check_l8_position_vs_noise`): per-position mean
   and stdev within a page (position 0 = earliest-visited line of that page in a launch), flagging
   if position 0 differs from the rest by more than `3x` the average within-position stdev (or
   10 cyc, whichever is larger).
8. **Item 7**: `fit_axis_gmm` now reports raw mean/std and a 3-sigma-cleaned mean (DGNA's own
   stated cleaning rule: drop samples beyond `mu_hi + 3*sigma_hi`) side by side in `summary.md`'s
   GMM table. The cleaned number is informational only — nothing in this file silently drops
   samples before computing `mu_lo`/`mu_hi`/`gap`, which are always the raw fit.
9. **Item 8**: `k_instr_ablation` times `ld.global.u8` (DGNA's instruction), `ld.global.cg.u32`
   (this file's default), and `ld.volatile.global.u32` on three distinct cold lines in one flush,
   printed in the calibration table as a per-instruction offset vs the `.cg` baseline.

### Per-item status (1-8), exactly as asked

| item | WRITTEN+RUN | WRITTEN-NOT-RUN | NOT IMPLEMENTED |
|---|---|---|---|
| 1 (CTRL_DOUBLE hard abort + strict GATE_ORDER) | — | binary-side gate (`ctrl_double_presweep_gate`); `check_sass.sh` unchanged in mechanism (still text-pattern; exits nonzero on violation already) | — |
| 2 (pointer fetch fix) | — | `clock64_dep_ptr` + the three kernel edits | — |
| 3 (TLB: describe + verify, <30 cyc) | **`test_analyzer.py`'s synthetic exercise of `check_tlb_cold_axis`'s logic path** | the check itself, on real data | — |
| 4 (off-by-one shift test) | **yes — Test 6, shown below** | — | — |
| 5 (A1 range gate) | **yes — Test 5, shown below** | — | — |
| 6 (regression tests) | **yes — all 6 tests, shown below** | — | — |
| 7 (gap-based calibration, raw/cleaned means) | — | `fit_axis_gmm`'s new fields + `summary.md` reporting | the "compare gap/ratios to DGNA" framing is still A1's job (item 5), not a separate gate — flagging this as a possible gap: item 7 may want its own explicit ratio-based verdict distinct from A1's absolute-range one, which I did not add |
| 8 (instruction ablation) | — | `k_instr_ablation` + calibration table wiring | — |
| L13 (ABBA sweep) | — | — | **still not implemented** (carried over from round 3) |
| L8 automated (carried over) | — | `check_l8_position_vs_noise`, implemented this round | — |

**`CONFIRMED BY` on every decision above is `PENDING <gate name>`.** I have not compiled this,
run `check_sass.sh`, or run a smoke test on a GPU. The synthetic-data tests below are real, run,
and shown — they test the analyzer's logic, not the binary's hardware behavior.

### What was actually run (`python3 test_analyzer.py`), in full

```
=== Test 1: constant data (all 2.0 cycles) -> every gate FAIL/DEGENERATE ===
[PASS] constant data flagged DEGENERATE
[PASS] GATE_FLOOR also independently catches it

=== Test 2: planted truth -> recovers exactly ===
[PASS] rank-1 mismatch 0, sides 2/2, held-out accuracy 1.0

=== Test 3: shuffled labels null -> chance accuracy ===
[PASS] acc=0.562, mismatch rate=0.3594

=== Test 4: GPC split that is NOT the side split -> no false claim ===
[PASS] rank-1 recovers the GPC structure without claiming it validates home(page)

=== Test 5 (item 6): smoke2 signature -> A1 FAIL, run INVALID ===
[PASS] A1 range gate FAILS (mu_lo=716.3 mu_hi=1170.5 gap=454.1)
[PASS] CTRL_DOUBLE detected as inverted (first_mean=17.1 second_mean=806.9)

=== Test 6 (item 6): shifted-labels data -> shift test flags INVALID ===
[PASS] per_shift_mismatch_rate={'-1': 0.0, '0': 0.2734375, '1': 0.2578125}

ALL CHECKS PASSED
```
Two of these tests failed on their first implementation attempt and were fixed, not hidden:
- **Test 6** first used the SAME page-visiting order for every `(sm, rep)` launch, so any fixed
  shift was still a globally-consistent relabeling — perfectly rank-1 regardless of shift, so all
  three shift hypotheses scored 0.0 mismatch. Matches round 3's Test 3 mistake exactly (a uniform
  per-SM transformation preserves rank-1 validity; it has to be per-launch-independent to actually
  test anything). Fixed by giving each `(sm, rep)` launch its own independently shuffled page
  order, mirroring `run_axis_cold`'s real `std::shuffle` call.

### Exact cluster commands, in order, and what each output must look like to proceed

```
# 1. Build
nvcc -O3 -arch=sm_90 -lineinfo -o xor_probe_v2 xor_probe_v2.cu -lcuda
# must exit 0, no "zero LDG" surprises reported by nvcc itself (unlikely but watch stderr)

# 2. SASS gate — must exit 0
bash check_sass.sh xor_probe_v2
# expect: every k_flush/k_pin_time_loads/k_pin_time_double/k_pin_chase line shows >=1
# LDG.E.STRONG.GPU; k_pin_time_atomic shows >=1 ATOM; every GATE_ORDER line says "OK", none say FAIL.
# If anything says FAIL, STOP — do not proceed to step 3.

# 3. Smoke run — must pass CTRL_DOUBLE before the sweep starts
./xor_probe_v2 --outdir /tmp/xor_v2_smoke4 --sms 0,64 --chunks 4 --windows-per-chunk 1 --lines 4 \
  --axis cold --load 0 --reps 5 --seed 1
# Watch stdout IN ORDER: "sanity check: median..." (GATE_COLD_FLOOR, exits 3 on fail) ->
# calibration table (DGNA reference + CTRL_L1 + instruction ablation) -> "CTRL_DOUBLE pre-sweep
# gate: ... pass_frac=..." (must be >=0.95, else it exits 4 and prints the LIES table right there —
# if that happens, STOP, do not proceed) -> only then does the main sweep run.
# At the end: the LIES table. Check L7 GATE_SMID = PASS and L9 DRIFT/FOREIGN_PID = PASS there.

# 4. Analyze
python3 analyze_xor.py --outdir /tmp/xor_v2_smoke4/analysis /tmp/xor_v2_smoke4/cold_*/
cat /tmp/xor_v2_smoke4/analysis/summary.md
# Check, in this order: not DEGENERATE/L7/GATE_FLOOR/shift-test-blocked -> A1 PASS with mu_lo/mu_hi/
# gap inside the stated ranges -> ctrl_flush_fail_rate < 0.05 -> A2/A3 not BLOCKED -> ITEM 3
# CTRL_TLB and L8 position-vs-noise both reported (not "insufficient data") and not FAIL/FLAG.
```
Paste back check_sass.sh's output and the smoke run's full stdout (calibration table through the
LIES table) — those two are what I most need to see before trusting anything downstream.

## Round 4b: compile error + check_sass.sh rewrite (cluster compile failed, nothing new confirmed)

The compile failed: `g_ctrl_double_gate_ran`, `g_ctrl_double_gate_fail`,
`g_ctrl_double_first_mean`, `g_ctrl_double_second_mean`, `g_ctrl_double_pass_frac` were declared
AFTER `print_lies_table`'s first use of them — C++ has no forward visibility for a file-scope
variable the way it does for a function prototype. Fixed: moved the declarations into the
discriminant-state block near the top of the file, well before `print_lies_table`. **I then wrote
a script that mechanically scans every other `g_*` global's first declaration against its first
use across the whole file (not a visual re-check) — it found no other instance of this bug.**

`check_sass.sh`'s consumer detection was rewritten from a substring grep to real operand
tokenization (strip the destination operand, split on commas outside brackets, match register
numbers with a boundary that rejects a preceding `U`, treat `Rn.64` as reading both `Rn` and
`Rn+1`). A self-test with your three exact lines (`UR6` false positive, `IMAD...R9` destination
false positive, `IADD3...R6` genuine positive) now runs first and aborts the whole script if it
fails. `k_pin_chase`'s LDG count is now an exact-2 assertion, not a loose `>=1`.

**I ran this locally** — not on the cluster (no cuobjdump here), but I extracted the embedded
Python logic and fed it synthetic `cuobjdump`-shaped text reproducing your reported SASS exactly
(`k_pin_time_double` showing only the `LDG.E.64.CONSTANT` address fetch between two `CS2R`s, the
timed load entirely outside the window):

```
== check_sass.sh self-test (must pass before anything else runs) ==
  [OK] consumes_as_source('LDG.E.64.CONSTANT R2, desc[UR6][R2.64]', 'R6') = False
  [OK] consumes_as_source('IMAD.MOV.U32 R9, RZ, RZ, RZ', 'R9') = False
  [OK] consumes_as_source('IADD3 R10, R6, R4, RZ', 'R6') = True

== GATE_SASS ==
  k_pin_time_double: 0 LDG.E.STRONG.GPU
  GATE_SASS FAIL: k_pin_time_double has 0 LDG.E.STRONG.GPU
  k_pin_chase: 2 LDG.E.STRONG.GPU

== GATE_ORDER ==
  k_pin_time_loads: OK (-> R8 -> consumed by ISETP.EQ.AND ...)
  k_pin_time_double: no LDG.E.STRONG.GPU instruction between the first two CS2R reads
  GATE_ORDER FAIL: k_pin_time_double
  k_pin_chase: OK (-> R8 -> consumed by LDG.E.STRONG.GPU R8, [R8.64])

check_sass.sh: FAIL — do not run the matrix on this binary.
```
This reproduces your evidence correctly (both the survival-level failure and the ordering
failure) and does not false-OK on the `UR6`/destination-operand traps. I also found and fixed a
bug in my own fix while doing this: `operands_of()` didn't strip `cuobjdump`'s leading
`/*0020*/` address-offset marker, so on realistic multi-field lines it treated that marker as the
opcode and the real opcode as an "operand," silently breaking `dest_reg()` on every real line
(the self-test's bare lines don't have the marker, so they didn't catch it — only testing against
marker-bearing synthetic text did). Fixed and re-verified above.

**`clock64_dep_ptr`** (item 4):
```cuda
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
```
`%1` (the pointer value `pp`) is referenced literally in the template text, in the `setp.eq.u64`
line — this is the fix for the exact round-0 bug (an operand declared but never appearing in the
template, which let ptxas prove no dependency existed and eliminate the feeding load). Still
unverified in SASS on real hardware — `check_sass.sh`'s `GATE_ORDER` is what confirms or denies
this once the compile succeeds.

None of this has run on a GPU. The synthetic-SASS verification above tests the shell/Python
parsing logic in `check_sass.sh`, not the compiled binary's actual behavior.
