# Bundle: round 6 addenda 1+2, regime attribution, round 7

**Stored:** 2026-10-24 (session date; bundle itself timestamped 24 Oct 2026, 22:50 IST in its own header). Saved verbatim, full text, as received.

## Precedence and reconciliation (read first)

1. **Order of authority:** round 7 > addendum 2 > addendum 1 > round 6. Where two parts conflict, the later one wins.
2. **Stressor timestamps.** Addendum 1 says "k_stressor has no globaltimer start/stop; add per-block gt_first/gt_last". You've since confirmed that ts_out reads %globaltimer (rev17w.cu:1403/:1409), so the kernel-level min/max exists and round-6 start_offset_ns/overlap_frac stand. Still add **per-block** gt_first/gt_last, per round 7 STEP 1: min/max can't show a second wave.
3. **Addendum 1, STEP 2 correction.** Superseded by your round-6 implementation plus round 7 STEP 1. Don't redo it; extend it.
4. **Addendum 1, D1 attachment.** It needs master_f18_f18b.csv and the f18/f18b batch directories. Veer attaches them separately; skip D1 until they arrive.
5. **Addendum 2.** Items 1–5 (the parallel STEP 6, the `$n_out` bug, MiB units, the pmon MPS_SERVER handling, runtime) and D11–D14 plus its logging items all apply. Round 7 STEP 3 replaces the round-6 STEP 6 batch.
6. **Combined launches.tsv schema.** Round 7 STEP 1 is the master schema. Fold addendum 2's "log base VAs per rig" and "victim smid in every phase" into it. Write one file, not several.
7. **exp7.c:** unrelated to this work. Ignore it.
8. **Gilman & Walls:** the method sentences quoted in round 7 are enough. Veer may attach the full text; don't wait for it.
9. **Suggested order of work:**
   - STEP 0 (done);
   - the addendum 2 corrections, items 1–5;
   - the S1a–S1c answers and D3, D4, D6–D9, D11–D14, which are code-reading and offline;
   - round 7 STEP 1, with the gate;
   - STEP 2 G-A, G-B, G-C, G-D;
   - STEP 3 commands;
   - STEP 4 flags and commands;
   - STEP 5.
   Report after STEP 1 plus its gate if it gets long.

---------------------------------------------------------------------

# PART 1 — regime_attribution_2026-10-24.md

# What changes with the regime, and what doesn't: a sweep of all F18/F18b logs (24 Oct, ~21:45 IST)

- Data: 20 processes (F18 with MPS on, F18b with MPS off). Each process has about 28 stressor launches: S10 ×4, S11 warm ×1, S11.4 ×7, S11.4b ×13, S12 ×3.
- Scripts: `ana2/launches.py`, `sticky.py`, `kin.py`, `stalls.py`, `farpos.py`.
- **Exploratory.** About 40 variables were scanned, so anything that wasn't pre-registered needs a fresh test before it's claimed.

## 1. Where the regime "moves"

| Level | Does it change? | Evidence |
|---|---|---|
| Between processes | Yes, about 50/50 | 10 B-behaving processes out of 20 (counting r3_n0 as B) |
| Between launches in one process | Almost never | 560 separable launch measurements: 275 at the B pole, 280 at the A pole, 5 in between. One full flip in all 20 processes: r3_n0, S11.4b at 100 MiB, B→A, after which S12 is back to B. Two partial excursions (F18b r3_n1 and r5_n0 at 20 MiB, score 0.31–0.34). **All three excursions go B→A; there are none in A processes.** |
| Within a launch | Eviction rises over hops (A reaches a plateau, B doesn't) | see the audit doc |

**Conclusion (high confidence): the regime is a sticky per-process state.** About 25 consecutive launches inside a process, including fresh `make_rig` setups, keep the same regime.

## 2. Process-level variables tested against the regime (n = 20)

| Variable | Result | Verdict |
|---|---|---|
| **Victim near/far placement, hop by hop** (the set of floor hops with 400–540 cyc) | **Identical across all 10 processes within a batch, A and B alike: Jaccard ≥ 0.987.** Between batches (MPS on vs off) it's 0.31. Two independent random sets would give about 0.14 | **Excluded, high confidence.** The victim's placement relative to its SM doesn't move within a batch, but the regime does. This supersedes the count-based P1b. MPS changed placement, which explains the ~1% far-count shift between batches |
| Host NUMA node | F18: n0 3A/2B, n1 3A/2B. F18b (r3_n0 as B): n0 3A/2B, n1 1A/4B | not supported (n.s.) |
| MPS | B occurs both on and off | excluded |
| Sequence / alternation between consecutive processes | switches 5/9 (F18, p = 0.50) and 6/9 (F18b, p = 0.25) | not supported |
| SM clock | 1977.5–1978.3 MHz everywhere | excluded |
| Co-tenant activity | 0 SM samples | excluded (1 s sampling) |
| §4 probe far count | no separation within F18b | not predictive |
| Warm-victim probe shape (bimodal/unimodal) | mixed across both regimes | not predictive |
| Binary | the same in all 20 runs | excluded |

**No logged process-level variable explains the regime.** Every candidate that remains is a variable we never logged:
- the stressor buffer's physical placement;
- the stressor's SM and block placement;
- the stressor's start time and overlap with the victim;
- kernel arrival order;
- L2 set-aside / persistence state;
- the victim's SM ID.

## 3. Signatures of A, with no exceptions across the 20 processes

1. More eviction at every level. Plateau e@100 is 0.99–1.00 in A against 0.27–0.45 in B.
2. Coex p50 is about 16 cyc higher in every phase. S12 unpinned is about 22 cyc higher.
3. S12 pinned recovers less: 514 vs 380 with MPS off, 587 vs 566 with MPS on.
4. **New: a per-process set of giant victim stalls.**
   - Every A process has a fixed set of 88–115 victim hops that take 44k–436k cycles each (median about 95k cycles, about 48 µs).
   - The same set appears at all 13 levels, including the 2.5 MiB stressor, so the stall count doesn't depend on stressor size. The stall size per hop varies randomly between levels (r = 0.02).
   - None in the floor (no stressor), and none in any B process or in r3_n0 (A\*), even at its A-like 100 MiB level.
   - The sets differ between processes even though the victim placement is identical. Two pairs match exactly: F18 r1_n0 = r1_n1, and F18b r1_n0 = r4_n0.
   - So the stalls are tied to particular victim addresses, under a mapping that is **not** the victim's own placement. They are triggered by any stressor being present, and they appear only in A processes.
   - They take about 80% of the victim's timed time in A, which is why A levels take about 6 ms against about 0.8 ms in B.
   - They probably explain F24's "≥ 900 cyc, about 2.6%" population. F24's TLB-first-touch hypothesis is now unlikely: the stalls are absent in the floor and in B.
   - Effect on W50: excluding them moves W50 by +0.16 (plateau) to +0.23 MiB (raw). Small, but they should be excluded and reported as their own class.
   - Mechanism: unknown. A ~50 µs scale is far above any cache or DRAM effect, and closer to fault, replay or preemption timescales. That's speculation.
5. Wall time is longer (357–382 s vs 266–279 s). That's a consequence of the signatures, not a cause.

## 4. Units (correction)
The harness's "MB" is MiB: L2 = 52,428,800 B prints as "50.0 MB", and the victim's 20 "MB" = 5,242,880 elements × 4 B. So every stressor level and every W50 we have reported is in MiB. Corrected headline: high-regime W50 plateau = 18.22 MiB (19.1 MB), or 18.38 MiB with stall hops excluded, at V = 20 MiB. Earlier docs that compared W50 "MB" against V = 20.97 MB mixed units. This is F104.

## 5. What this points at
- The A/B determinant is set once per process, is not the victim's placement or SM side, and leaves a fingerprint (the stall set) that varies between processes and occasionally repeats exactly.
- The leading untested candidates are stressor-side, per process: the stressor buffer's physical placement and its block/SM layout. Kernel arrival order is less likely now, because it would vary per launch and the regime almost never does.

## 6. Offline tests now possible (no GPU)
- Rebuild the victim chain (glibc rand with the default seed; F81) and map the stall hops to VA offsets. Do they cluster within 4 KB, 64 KB or 2 MB pages? Is that the same in every A process?
- Read `make_rig`. What gets allocated or freed per section? Is the stressor buffer reused or reallocated? Is the victim's SM fixed?

## 7. GPU tests, smallest first
- rev17w with the stressor smid, timing and rounds per launch. Do A and B processes differ in their stressor block layout or start offset?
- Log the stressor buffer base VA, plus the device pointer of every allocation per process.
- A deliberate stall probe: inside one A process, time the stall hops with no stressor, with a stressor of 1 block, and with one SM. That shows what triggers them.

---------------------------------------------------------------------
# PART 2 — rev17w_round6_addendum.md (addendum 1)

# Round 6 ADDENDUM (24 Oct, ~21:15 IST)

Apply this on top of the round-6 prompt you already have.
- It changes nothing except where a line below says REPLACES or CORRECTS.
- If you have already started STEP 2, stop at a clean point and read this first.
- Attached:
  - master_f18_f18b.csv: my per-run table, 20 rows.
  - The f18 and f18b batch directories.

## Correction to round 6 STEP 2 (CORRECTS)
Per run_protocol_2026-10-24.md C4s/C4a, the cluster build of rev17w already passed the skeleton gate and already contains:
- k_concurrent_hops: gt_first/gt_last (CS2R GLOBALTIMERLO + STG.E.64) and victim_smid (STG.E);
- k_stressor: rounds (REDG.E.ADD.64) and per-block smid (@!P STG.E).

The stressor has no globaltimer start/stop. So STEP 2 reduces to the following:
1. Confirm, with file:line, that the items above exist in the rev17w you hold, and give its sha256.
   - Expected sha256 prefix: 18b023e8.
   - If yours differs, stop and tell me.
2. Add per-block gt_first/gt_last to k_stressor only:
   - CS2R globaltimer, then STG, before the loop entry and after the loop exit;
   - nothing inside the loop.
3. Derive the STEP 2 columns on the host, from the existing and new fields.

Updated gate expectation for k_stressor:
- added = REDG + STG (smid) + 2× CS2R GLOBALTIMER + 2× STG.E.64;
- removed = 0.

## Additions to round 6 STEP 1 (ADDS)

S1a. Grid and residency. This is Gilman et al. 2021: the leftover policy and most-room block placement. Report for both k_stressor and k_concurrent_hops:
- grid size, block size, registers per thread and shared memory per block;
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for each;
- whether the stressor's grid is ≤ max active blocks × 132, i.e. a single wave.

S1b. Launch order, for each point:
- the order of the launch calls (file:line);
- whether anything enforces which kernel reaches the GPU first (an event, go_flag, or a stream dependency);
- how each kernel waits for the other.

Pre-registered:
- If the stressor's grid is larger than one wave and arrival order isn't enforced, B points should show victim_start after the first stressor wave, plus partial overlap.
- If the grid fits in one wave, the leftover-policy mechanism is out.

S1c. What do `bandwidth_gbps`, `s12_unpinned_p50_cyc` and `s12_pinned_p50_cyc` measure? For each, give the kernel, the buffer, the grid, and file:line. See D6 for why this matters.

## STEP 7 — data-integrity audit of the evidence against placement (NEW; offline; read-only; no GPU)

**Why this step exists.** Three results were used to argue that victim placement does not cause the A/B regime:
- **P1:** the §4 partition-probe far count doesn't predict the regime (4/10 in F18b).
- **P1b:** floor far hits shifted from 1006–1012 (F18) to 993–1002 (F18b).
- **Within F18b:** floor far hits are 993–1002 in both A and B runs.

Before that conclusion goes in a paper, check whether those measurements mean what we think. Each item gets PASS, FAIL or UNKNOWN, with file:line or a command and its output as evidence.

**D1. Independent re-derivation.**
- Write your own script; don't use mine. For all 20 runs compute:
  - the regime: evict@100 MB over hops 1..4095 at lat_cyc_raw > 540, A if ≥ 0.5;
  - floor far hits: 400 < lat < 540 over floor hops 1..4095;
  - floor hops ≥ 600;
  - probe far count: round(partition_hi_frac × 4096);
  - W50 four ways, each a linear crossing of 0.5 on the 13-point grid: normalized (y − f0)/(y100 − f0); raw; plateau (hops 2048..4095 only); Q1 (hops 1..1023).
- Diff your values against master_f18_f18b.csv.
  - Tolerances: 0 for counts, 0.005 for fractions, 0.02 MB for W50.
  - List every mismatch.
- Also report whether hop 0 should be excluded. Is it a cold or first-touch hop in k_concurrent_hops? Give file:line.

**D2. Provenance.**
- Every evict_curve.csv has 57,344 data rows. Confirm.
- Run the F19 block-hash detector across all 20 CSVs and, if you have them, the 26 old ones. Report any shared blocks.
- Confirm that every RUN/SUMMARY line names binary bed19d24c26dc81a.

**D3. What the §4 partition probe measures. This is what P1 rests on.**
- Which buffer does it time? Is that the victim allocation, or a separate one?
- Which SM runs it, and is that SM pinned or logged?
- Cold or warm? How is the k-means split chosen?
- Context: the valley at 380–460 cycles is empty in all 20 runs, so the threshold choice can't move the count. Confirm this from the histogram lines.
- If the probe runs on an unpinned SM, the far count mixes page placement with the probe SM's side. Then P1 tested that mixture, not placement. State which case holds.

**D4. What floor_far_hits measures. This is what P1b and the within-F18b comparison rest on.**
- Which SM times the victim floor in base? Is it pinned? Is it the same SM that times the S11.4b points?
- If the victim's SM is not pinned, a constant far-hit count across A and B means both the SM side and the page split held constant, or they cancelled out. State which reading the code supports.

**D5. Robustness of the regime label.**
- Re-label all 20 runs at thresholds 540, 570 and 600, and on plateau hops only.
- Does any run change label? r3_n0 is the expected borderline case.

**D6. MPS confound between the batches.** F18 ran with an accidental MPS daemon (F93); F18b ran without one. Between the two batches:

| Quantity | F18 | F18b |
|---|---|---|
| bandwidth_gbps | 325–350 | 148–150 |
| s12_pinned, A runs | 586–588 | 512–515 |
| s12_pinned, B runs | 565–566 | 377–384 |
| floor far hits | 1006–1012 | 993–1002 |

l2_lat, hbm_lat, warm_solo, warm_coex, null and the SM clock did not change.

P1 and P1b were derived from MPS-on data and tested on MPS-off data. Using S1c, answer:
- whether MPS can change those three measurements, and how;
- whether P1b's failure is evidence about placement drift or about MPS;
- separately, whether P1's failure holds within F18b alone. It does on the numbers (no separation within one condition); confirm it.

**D7. Clock.**
- Parse every `[sweep] SM clock ... ratio cal/sweep` line in all 20 stdout.logs.
- Report the min and max ratio. Pass: within ±0.2%.

**D8. Threshold edge.**
- The far-L2 band runs up to about 540–560 cycles; the histogram bin 540–560 has a count of about 3.
- Per run, count floor hops in (540, 600). Those would be counted as evictions at thr 540.
- Report the maximum over the 20 runs, and whether it differs between A and B runs.

**D9. clk_dep (F35) at the boundary.**
- The per-hop sample can carry the previous hop's stall.
- Estimate how many hops near a regime boundary could flip class because of this. Use the adjacent-hop latency correlation in the floor data.
- Report the bound.

**D10. Who the GPU 0 tenant is.** This one is a cluster command; write it for me to run, don't run it.
- Give one read-only command that maps the vLLM PID 2168555 on GPU 0 to its user and job.
- Example: `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv` + `ps -o user,pid,etime,cmd -p 2168555`.

**Output for STEP 7:**
- the table D1–D10 with verdicts and evidence;
- one paragraph: "The evidence against victim-side placement [survives | is weakened | is void] because …";
- which of P1, P1b and the within-F18b comparison still stand, each in a single sentence.

Rules for STEP 7: read-only. Don't modify any data file. Your scripts go in w50_place/audit/, with their sha256.

---------------------------------------------------------------------
# PART 3 — rev17w_round6_addendum2.md (addendum 2)

# Round 6 ADDENDUM 2 (24 Oct, ~21:50 IST): review of your round-6 report, plus new audit items

If addendum 1 (S1a–S1c, the STEP 2 correction, STEP 7 D1–D10) hasn't reached you, it's attached. Apply both.

## Fixes to your report (CORRECTS)

1. **STEP 6 runs 6 processes concurrently on one GPU.** That's wrong: `for i in 1..6; do ... & done; wait`.
   - Without MPS, separate processes on one GPU are time-sliced against each other (Gilman et al.).
   - That would contaminate every run with our own processes and destroy the measurement.
   - Make the batch strictly sequential: one process at a time, each with its own pmon window.
2. **C4r loop bug.** `--outdir w_r$n_out` parses as `$n_out` (unset), so all three runs write to `w_r`. Runs 2 and 3 then fail, because outdir refuses an existing directory.
   - Use `w_r${n}_out` and `base_r${n}.log`.
   - Add numactl node 0, and pmon per run.
3. **50 / 100 MB points.** The harness's "MB" is MiB (L2 = 52,428,800 B prints as "50.0 MB"). The points labelled 50.00 and 100.00 are exactly 50 and 100 MiB. No new flag is needed; use those rows. Write units as MiB in every new output column and every label.
4. **pmon parser.** Your root cause (a legend line without #) is not what happened on the cluster.
   - The real false CONTAMINATED labels in F18 came from the MPS server PID (`nvidia-cuda-mps`), which carries client SM% under MPS and was counted as foreign.
   - Handle it this way:
     a. Treat the `nvidia-cuda-mps` PID as "MPS_SERVER", not foreign.
     b. If it's present, label the run MPS_ON and mark pmon attribution as blind.
     c. Keep your numeric-PID guard.
   - Test it against the real files I'm attaching now: f18 (MPS on) and f18b (MPS off) pmon.log, 10 each.
     - f18b: tenant 2168555 SM samples = 0, `base` > 0.
     - f18: MPS_ON detected, and not CONTAMINATED.
5. **Runtime.** A full `base` run takes 266–382 s measured (F18/F18b). Re-estimate `--w50-only` from the phases it actually runs, and say what you skipped.

## New STEP 7 items (ADDS); offline; zero GPU. Context: regime_attribution_2026-10-24.md

- **D11. Giant stalls.** In every A-regime process, a fixed set of 88–115 victim hops take 44k–436k cyc.
  - They occur at all 13 stressor levels, at the same hop indices, and never in the floor.
  - B processes have none.
  - The sets differ between processes. Two pairs match exactly: F18 r1_n0 = r1_n1; F18b r1_n0 = r4_n0.
  - Do this:
    a. Reconstruct the victim chain: chase_fill with glibc rand() at the default seed (srand never called, F81), in the same call order as the w50build. Map each hop index to an element offset and a byte offset.
    b. For each A process's stall set (hops with lat_cyc_raw > 5000 at coarse_20.00), report the offsets. Do they cluster within 4 KB, 64 KB or 2 MB pages? How many distinct pages do they touch, and how many would 100 random hops touch?
    c. Is anything in k_concurrent_hops or k_stressor address-dependent and able to take tens of µs? Check flags, atomics, polls and page-boundary logic, and give file:line.
- **D12. Victim far-hit positions are identical across all 10 processes in a batch** (Jaccard ≥ 0.987). From the code: is the victim kernel's SM fixed (same smid every launch)? Does the allocator get the same VA every process? Give file:line, and the logged values if rev17w records them.
- **D13. Rig lifecycle.** For each `make_rig` call (S10 ×4, S11, S11.4, S11.4b, S12):
  - which buffers are allocated and which are freed;
  - is the stressor buffer reused or reallocated?
  - The regime persists across about 25 launches and several rigs inside one process. So whatever sets it either survives re-allocation or isn't an allocation.
- **D14. S12.** What `s12_pinned` does: the cudaAccessPolicyWindow and cudaLimitPersistingL2CacheSize calls, the order they're made in, and whether the persisting-L2 limit or set-aside is reset at process exit (cudaCtxResetPersistingL2Cache). The regime separates strongly on s12_pinned with MPS off (514 vs 380), and the set-aside is device-level state.

## Logging to add now (logging only, same gate rules)
- The device pointer, i.e. base VA, of the victim, the stressor and the flush buffer, per rig. Write them to the cal JSON.
- The victim smid per launch. You said it's wired; confirm it gets written for S10, S11 and S12, not just S11.4b.
- Per-block stressor gt_first: `ts_out` min/max only gives the earliest and latest block, and a second wave would be invisible. A per-block start time costs one STG per block, outside the loop.

---------------------------------------------------------------------

# PART 4 — rev17w_round7_prompt.md (round 7)

# Round 7 — SM/time checks, Gilman-method checks, and a process-state sweep (24 Oct 2026)

This builds on the round-6 prompt and addenda 1 and 2. Nothing here replaces them except where a line says REPLACES. Read regime_attribution_2026-10-24.md first.

## What we now know (from the existing F18/F18b data, offline)
- The regime is a sticky per-process state.
  - About 25 stressor launches per process stay in one regime.
  - Across 20 processes there is one full flip (r3_n0, S11.4b at 100 MiB, B→A, then back to B for S12) and two partial excursions, all B→A.
- Victim near/far placement is identical hop-by-hop across all 10 processes of a batch, A and B alike (Jaccard ≥ 0.987). The victim's placement is not the cause.
- **Giant stalls.** Every A process has a fixed set of 88–115 victim hops that take 44k–436k cycles (median about 48 µs).
  - The same hop indices stall at all 13 stressor levels, including 2.5 MiB. None stall in the floor (no stressor).
  - B processes have none, and r3_n0 has none even at its A-like level.
  - The set differs between processes. Two pairs match exactly.
- All units are MiB.
- Goal of this round: (1) log enough SM and time detail to see what differs between A and B processes; (2) run Gilman et al.'s own checks on our harness; (3) settle firmly whether the regime is a property of the process, and which process-level condition sets it.

## STEP 0 — check the existing timestamps before relying on them
- k_stressor's pre-existing `ts_out` uses atomicMin/atomicMax. Which clock does it read: `%globaltimer` or `clock64`/`%clock`? Give file:line.
  - If it's clock64 or %clock, min/max across blocks on different SMs is meaningless: those are per-SM counters, not synchronized. Then start_offset_ns and overlap_frac from round 6 are invalid. Switch ts_out to %globaltimer, the same as the victim's gt_first/gt_last.
- What's the resolution of %globaltimer on this driver? Measure it: one thread, 10,000 back-to-back reads, report the distinct increments. NVIDIA documents a default update granularity of about 1 µs on some parts. Report what we get, and use that as the floor for every timing claim below.

## STEP 1 — SM and time logging (logging only; default path byte-identical in behaviour; same F92 gate)
For every stressor launch in every phase (S10, S11, S11.4, S11.4b, S12), not just S11.4b, write to a per-launch file `launches.tsv`:
- phase, level (MiB), repeat;
- victim: smid, gt_first, gt_last;
- stressor: grid, block, per-block smid, per-block gt_first/gt_last (%globaltimer, one STG each, outside the loop), per-block rounds;
- derived: n_distinct_stressor_sms; victim_sm_shared (does any stressor block sit on the victim's SM); start_offset_ns; overlap_frac; stressor_first_block_start → last_block_start spread (this detects a second wave);
- the victim, stressor and flush buffer base VAs per rig.

Gate expectation: additions only. Every added opcode is accounted for and sits outside the timed loops.

## STEP 2 — Gilman et al. 2021 checks, applied to our harness
Source: Gilman & Walls, "Characterizing Concurrency Mechanisms for NVIDIA GPUs under Deep Learning Workloads", arXiv 2110.00459v1. It is attached as text. The method sentences are quoted verbatim below. Implement each check as stated, adapted only where noted.

**G-A. Time-slice gap probe (their §5).** Verbatim:
> "We launched two kernels as separate applications, with one thread block per SM each. Consequently, these kernels executed in alternating time slices. One thread in each thread block wrote the contents of the global timer register to local memory repeatedly, and we compared these time stamps across the two kernels to ascertain the amount of time between time slices. We observed an average time of approximately 145𝜇s between recorded values; assuming half that time is spent saving the context of one kernel and the other half is spent resuming the context of the other, the time to save state is 73𝜇s."

Build `gilman_slice.cu`, a new file under 200 lines. The sentinel kernel:
- one block per SM (grid = 132), one thread active;
- the active thread writes %globaltimer into a per-block ring buffer as fast as it can for T seconds;
- the ring is held in global memory, not local, so the host can read it. Note this deviation from their "local memory".

Host analysis: per block, find gaps > 10 µs between consecutive stamps. A gap that all 132 blocks share at the same time is a whole-GPU context switch.

Run three modes (commands written here, run by me):
- (i) alone, on our GPU with the resident tenant, T = 60 s. Does the idle vLLM tenant ever take a time slice?
- (ii) two copies as separate processes, at the same time, MPS off. This replicates Gilman. Report slice length (they saw ≈ 2 ms, round-robin) and gap (≈ 145 µs). It is ground-truth item G11, report only. Their GPU was an RTX 3090 (Ampere), not an H100.
- (iii) one copy at the same time as our `base`. This is a diagnostic only, never a W50 run. Do the sentinel's gaps line up with the victim's giant stalls?

**G-B. Victim-side timestamps, the same method inside our victim.** This is behind a new flag `--hop-gt` and is a diagnostic variant. It changes the victim loop, so its data is never used for W50, and the default path must be unchanged.
- The victim thread also records %globaltimer every hop.
- Report, for each stall hop (> 5,000 cyc): the globaltimer gap across that hop; and whether every stressor block's gt record (see STEP 1) shows a simultaneous pause. That needs per-block periodic stamps in the stressor too: add `--stressor-gt-every N`, diagnostic only.
- Classification for each stall:
  - **whole-GPU pause**: every block pauses together, so it's preemption or a context switch, i.e. time-based;
  - **victim-only**: the stressor keeps running, so it's an address-specific memory-system event.

**G-C. Block scheduling (their §2.1 and §4.3).** Verbatim:
> "A new block is assigned to an SM as soon as it has enough resources available to satisfy that block's resource requirements; which block it chooses to schedule next is determined by the leftover policy [3, 16], while the SM it chooses to place the next block on is chosen by the most-room policy [8]."

and

> "our experiments suggest that the blocks are scheduled according to the leftover policy, which dictates that all of the blocks from the most recently-arrived kernel must first be dispatched and executed on the GPU before any other kernels' blocks can be scheduled [3]."

Checks, using the STEP 1 logs and S1a/S1b from addendum 1:
- Does the stressor fit in one wave? Compare grid against `cudaOccupancyMaxActiveBlocksPerMultiprocessor` × 132.
- Per launch, which kernel's first block started first (victim gt_first vs the stressor's min block gt_first)?
- Is the victim block ever co-located with stressor blocks (victim_sm_shared)? Does that differ between A and B processes?

**G-D. Resource coexistence (their O3).** Verbatim:
> "We determined empirically that the resource requirements of any tasks being run simultaneously as separate processes cannot together exceed the resource limitations of the GPU, or an error will be thrown."

Check: report our process's total device allocation per rig, and the tenant's (`nvidia-smi --query-compute-apps=pid,used_memory`). Report the free memory at our process start (`cudaMemGetInfo`) and log it per process. The free pool is where our buffers land, so its size is a candidate process-level variable.

## STEP 3 — main smoke batch, strictly sequential (REPLACES round-6 STEP 6)
- One process at a time. Never `&`. Each process gets its own pmon window from −10 s to +10 s.
- Use a GPU with no foreign PID if there is one; otherwise GPU 0, and log the tenant.
- 10 processes of `rev17w --victim-mb 20 --w50-only --w50-log --w50-repeat 2`, all on numactl node 0. Node alternation is dropped; it was already tested.
- Then 2 processes with `--victim-hops 16384` (read the 50 and 100 MiB rows).
- The pre-registered H_late, H_fewSM, H_slow and H_none from round 6 still apply. Add H_stall: A processes show giant stalls classed as victim-only (G-B), and B processes show none.

## STEP 4 — process-state sweep (runs after STEP 3; this is the "is it the process?" test)
**Question:** is the regime set by process-level state, and if so, by which state?
- **Design:** the baseline B rate is about 0.5. Each condition below gets n = 8 sequential processes, and the conditions are interleaved in a fixed shuffled order. Write that order in the batch file before any run.
- **Pre-registered:**
  - A condition **controls** the regime if it gives ≥ 7 of 8 in the same regime (binomial p ≈ 0.035 against 0.5).
  - A condition is **null** if it gives 3–5 of 8.
  - Anything else is inconclusive; extend to 16.
- With 10 conditions, expect about 0.35 false "controls". Any control must replicate in a fresh n = 8 before it's claimed.

| # | Condition | What it varies | How |
|---|---|---|---|
| C0 | baseline | — | the STEP 3 command |
| C1 | in-process repeats | whether the regime survives re-measurement inside one process | `--w50-repeat 6` in one process. If the regime is identical across all 6 repeats in every process while still splitting 50/50 across processes, the regime is per-process, firmly |
| C2 | in-process re-allocation | whether it survives fresh buffers | `--allocs 4` (free and re-allocate the victim, stressor and flush between sweeps). Flips that track re-allocation → allocation; persistence → not allocation |
| C3 | pre-allocation offset | physical placement of all later buffers | new flag `--prealloc-mb X`, X ∈ {0, 256, 2048}: allocate and touch X MiB, hold it for the whole process, before any rig |
| C4 | allocator churn | the allocator's free-list state | new flag `--churn N`: 50 rounds of allocating and freeing random sizes 1–64 MiB before any rig |
| C5 | hardware queues | stream→hardware queue mapping and arrival order | env `CUDA_DEVICE_MAX_CONNECTIONS=1` vs `32` |
| C6 | module loading | first-launch latency per kernel | env `CUDA_MODULE_LOADING=EAGER` vs `LAZY` |
| C7 | launch order | which kernel arrives first | new flag `--launch-order victim-first / stressor-first` (event-enforced) |
| C8 | persisting-L2 state | device-level L2 set-aside | `--l2-reset-start`: call cudaCtxResetPersistingL2Cache and set cudaLimitPersistingL2CacheSize = 0 at start; vs the current behaviour |
| C9 | process spacing | carry-over from the previous process | `sleep 60` between processes vs back-to-back |
| C10 | our own idle co-tenant | the number of contexts on the GPU | start a second process that creates a context, allocates 1 GiB and sleeps for the whole run (the sentinel from G-A with T = 0 is fine) |

Rules:
- Every new flag defaults to off and doesn't change the default path.
- Static gate as in F92.
- C3, C4 and C8 are host-side only.
- C7 adds an event dependency, so it is a distinct variant. Its W50 is reported separately.

**Per process, report:**
- regime (pre-registered readout);
- giant stall count;
- STEP 1 summaries: stressor block layout, start offset, overlap, victim_sm_shared;
- free memory at start;
- base VAs.

**Final output of STEP 4:** a table of condition × regime counts, with the binomial p for each. Then one paragraph, choosing one:
- "The regime is / is not a per-process state (C1, C2). It is controlled by [condition(s)], replicated; not controlled by [others]."
- "No tested condition controls it."

## STEP 5 — r3_n0-type events
Flag every launch whose score falls between the poles, or on the other pole from its process's majority. Use the A/B reference medians from STEP 3, score = (x − B)/(A − B) on warm_coex, evict@level and s12. For each flagged launch, dump its STEP 1 record next to the median record of its process.

Question: what changed in that launch? Stressor block layout, start offset, victim_sm_shared, or nothing logged?

## Report back, then stop
- STEP 0 answers.
- The gate output, including a known-bad test.
- The new files with line counts and sha256.
- All commands for STEPs 2–4, in run order, with the expected runtime from measured numbers: base is 266–382 s. Time one `--w50-only` run locally if you can; otherwise say so.
- Do not run anything on the cluster, and do not claim results.
