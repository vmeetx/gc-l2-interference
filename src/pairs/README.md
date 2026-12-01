# pairs — PAIRS1 harness

Pre-registration: `docs/prereg/PAIRS1_2026-11-05.md` (card `c1ac7ba`, amendment 1 `a8f7e06`, amendment 2
`2383da9`, amendment 3 `efa806c` + 14i `c558c60`, amendment 4 `104829f`, amendment 4b `ba4deb4` + `b8ca746` + `6c2267c`, amendment 4c `cbcf3ba` + `c0a49bf`; `c0a49bf` is binding). One process = one cell = one sample. Vocabulary (Mosaic's):

| term | meaning |
|---|---|
| hp | latency-sensitive workload being timed (copy kernel or cuBLAS GEMM), partition A |
| be | best-effort co-runner, partition B |
| sampler | one-warp latency sampler (r7.2 `k_concurrent_hops`) over its own 20 MiB chain, partition A |
| residency_check | after be stops, the sampler times 4000 lines of its own buffer that its timed walk did not touch; `miss_frac` = share > 540 cycles |
| matched pair | two streaming be (`small`, `large`) with equal rate and different footprint (`pair.json`) |
| slowdown | median(co block medians) / median(solo block medians) − 1, per process |

Files: `common.cuh` (error/assert plumbing), `kernels.cuh` (verbatim r7.2 kernels), `ctx.cuh` (green
contexts, `LAUNCH`, mapped flags, persistence), `blas.cuh` (cuBLAS bf16: cublasGemmEx, and cuBLASLt for
`--blas lt`), `kernels_new.cuh` (k_stamp, k_spin, k_stream, k_occupy, k_copy, k_residency), `pairs.cu` (modes),
`run_pairs.sh` (batch runner), `gpuwatch.c` (NVML tenant watcher), `fake_pairs.sh` (GPU-free stand-in for the runner
self-test), `run_pairs.pbs` (PBS job).

## Build

Linux only (glibc `initstate`/`setstate`). Zero warnings expected.

```
nvcc -O2 -arch=sm_90 -std=c++17 src/pairs/pairs.cu -o build/pairs/pairs_sm90 -lcuda -lcublasLt -lcublas   # H100
nvcc -O2 -arch=sm_86 -std=c++17 src/pairs/pairs.cu -o build/pairs/pairs_local -lcuda -lcublasLt -lcublas  # laptop (smoke only)
```
On the cluster, after copying this folder to `~/w50/pairs`:
`cd ~/w50/pairs && nvcc -O2 -arch=sm_90 -std=c++17 pairs.cu -o pairs -lcuda -lcublasLt -lcublas`.

## Arguments

```
pairs --mode M --out DIR --binhash H16 [--reps N] [--tiny] [--split-a N] [--cell NAME] [mode args]
```
- `--out` must not exist (refused, exit 2). `--binhash` = first 16 hex of the binary's sha256 (the runner passes it).
- `--split-a`: A's SM count, a multiple of 8, default 40 (B = remainder). `--tiny` forces 8 and shrinks every
  buffer to <= 1 MiB (smoke only; laptop numbers are never data).
- `--reps`: block count for sens/matched/real/gate_isolation (even, default 6); reps for sampler/persist/onset
  (default 30); measurements per size for footprint_sweep (default 5); launches per timing for gate_cublas (default 20).
- `--hp`: `copy8 | copy12 | copy16` (MB = 10^6 bytes per array, X and Y in one allocation) | `gemm512` (M=512 N=K=4096).
- `--be`: `none | occupy | streamS` (S MiB, k_stream) `| chaseS` (r7.2 k_stressor over S MiB, 66x128)
  `| gateupM` (K=4096 N=28672) `| downM` (K=14336 N=4096), M in 1,4,16,64,256, `| prefill_gateup`
  (M=4096 K=4096 N=28672) `| gemm4096` (o at 4096 tokens) `| small | large` (need `--pair`). Shapes are vLLM
  main's fused Llama-3-8B layers; weights are stored [N,K] bf16 and out = x @ W^T (amendment 2 section 12).
- `--blas gemmex|lt` (default gemmex), for every cuBLAS be and hp GEMM. gemmex is PyTorch's default call
  `cublasGemmEx(T, N, N, M, K, W, x, out)`: bf16 in/out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, one handle per
  green context bound to the partition stream, with its own 32 MiB workspace. cuBLAS picks the algorithm
  internally, so G3 is logged as not observable. lt = cuBLASLt heuristic top-1, picked once and asserted
  unchanged (G3). Both paths are CPU-checked on 64 outputs.
- `--duty 25|50|100`: stream/small/large (globaltimer on/off, 200 us period) or cuBLAS be (k_spin off-phase).
  For cuBLAS the on-phase is a whole number of GEMMs, so the period is the nearest whole-GEMM multiple to 200 us
  and the duty fraction is exact; the realised period and on-fraction (from event timings) are logged per block
  and per process (meta.json `duty_realised`; amendment 3d).
- `--persist off|real|placebo --P MiB`: limit = min(P, persistingL2CacheMaxSize), set from A, read back in A and
  B; the window on the hp/sampler stream covers its own buffer (real) or an untouched equal-size buffer (placebo,
  allocated only: never written or read); hitRatio = min(1, limit/bytes); persisting hits, streaming misses.
  P = 0 sets no window (identical to off; amendment 3f).
- `--be-window off|streaming` (modes real and matched; amendment 2 section 11): streaming access-policy window on
  the be stream over the be's main buffer (stream footprint, or the GEMM weight), hitProp = missProp = streaming,
  hitRatio 1.0, clamped to accessPolicyMaxWindowSize (requested and clamped bytes in meta.json). It can be
  combined with `--persist real` (that window is on A's stream, this one on B's).

Every process: persistence reset (limit 0 + `cudaCtxResetPersistingL2Cache`) in every context at start and
exit; SM ids per partition; k_spin clock probe at start and end (clock drift logged; G7 FAIL only above 10%, a timer fault, amendment 4b 16c); wall-clock <->
globaltimer offset (G8); startup checks (k_copy 1 MiB output, 4096-hop chain returns to 0, residency checksum;
each GEMM shape CPU-checked on 64 outputs when it is set up) -> exit 3 on failure; B's SM count must equal
device SMs − split_a (fatal); G3 at exit (`--blas lt`: a fresh heuristic query must return the algo id, tile and
stages logged at the start). Persistence is also reset on the usage-error path and on SIGTERM/SIGINT (best
effort, exit 128+signal). k_occupy runs at its own full occupancy (blocks/SM from the occupancy API on k_occupy;
threads/SM logged). cuBLAS co-runner liveness: see below (14j per block for duty 100, 17a per process for duty < 100).

## Modes (exact args)

| mode | args | what |
|---|---|---|
| gate_cublas | `--mode gate_cublas [--blas lt]` | GEMM 8192^3, median of 20, in B vs the all-SM green context; G2 = G2a confinement (amendment 4b 16b): PASS if the ratio is within ±10% of dev_sms/B_sms (1.43 at 132/92). Descriptive: GEMM in B with vs without k_occupy saturating A, with B's SM clock (1-thread spin in B during the GEMMs) both ways (`G2_OCCUPY_DESCRIPTIVE`, meta `gate_G2.descriptive`); leakage onto A is judged by the per-process canary. Writes gate.txt `G2 PASS\|FAIL ...` (exit 0 either way). |
| gate_isolation | `--mode gate_isolation` | G11 (amendment 2 section 13): hp copy16 in A, ABABAB with k_occupy saturating B; PASS iff \|slowdown\| <= 5%. Writes gate.txt `G11 PASS\|FAIL slowdown=...` (exit 0 either way). |
| gate_primary | `--mode gate_primary` | spin_log (gc_verify) in A plus spin_log on the primary context, concurrently; counts primary blocks on A's SM ids (G2b, descriptive; gate.txt). The only mode that launches on the primary context. |
| footprint_sweep | `--mode footprint_sweep` | k_stream alone in B at 2,4,8,16,24,32,40,48 MiB: GB/s (median of 5 x 50 ms) + residency_check of its own buffer right after it stops; writes pair.json (small = 2 MiB, large = largest S >= 4 with >= 99% hits; rates within ±1%, else both throttled to 0.95x the slower; KS distance; `valid`). |
| sens | `--mode sens --hp X --be Y [--duty D]` | ABABAB, persistence off (duty only for stream be; amendment 3c) |
| matched | `--mode matched --hp copy8\|copy12\|copy16 --be small\|large --pair pair.json --persist off\|real\|placebo --P 24 [--be-window streaming]` | ABABAB, be GB/s logged |
| real | `--mode real --hp copy16\|gemm512 --be gateupM\|downM\|gemm4096\|prefill_gateup [--duty D] --persist off\|real --P 24 [--be-window streaming] [--blas lt]` | ABABAB |
| sampler | `--mode sampler --be Y [--duty D] [--split-a N] [--pair pair.json]` | per rep: a solo walk, then a co walk; in-window hit median/p90 (<= 540), in-window miss share, residency_check miss_frac after be stops |
| persist | `--mode persist --P 0\|10\|24` | sampler vs chase100, persistence real, window over the sampler's buffer |
| onset | `--mode onset --be stream48\|chase100\|gateup1\|down1\|gemm4096\|prefill_gateup` | solo walk duration W; then 30 reps: the sampler starts first, be starts 0.3 W after the sampler's start stamp (kernel be: device wait in k_stamp + globaltimer delay; cuBLAS: host thread waits, sleeps, enqueues); time zero = be's first stamp |

hp timing (sens/matched/real/gate_isolation): 6 alternating solo/co blocks, 20 back-to-back launches per block,
cudaEvents, median per block. G4 overlap = |hp span ∩ be span| / hp span from globaltimer stamps, asserted >= 0.90
(also per co rep in sampler/persist; not asserted in onset, where be starts late by design). Kernel be: launched
first, hp waits for be's start flag, host sets stop after the hp block, then syncs be. cuBLAS be: a host thread
(cuCtxSetCurrent first) enqueues GEMMs, <= 4 in flight (event ring). Only block 0 of k_stream/k_occupy reads
the mapped stop/go flags and relays them through device memory (a mapped read costs microseconds; other blocks
fall back to the mapped flag every 2 ms).

cuBLAS co-runner liveness (amendment 4, 14j): every GEMM is bracketed on the be stream by two device globaltimer
stamps written into a device ring; the be's started flag is set by the stamp after the first GEMM.
`be_busy_frac` = Σ |GEMM interval ∩ hp span| / hp span (hp span = device stamps before the first and after the last
hp launch of the block). Duty 100 (14j, per block): a co block is valid (`be_valid` = 1) only if `be_busy_frac` >=
0.8 x the realised on-fraction; an invalid block is a FAIL (GEMM_LIVENESS) and the process is excluded. Duty < 100
(amendment 4c 17a, per process): every co block must have >= 1 GEMM interval intersecting its hp span
(GEMM_LIVENESS_BLOCK, `be_valid` per block), and Σ over co blocks of |GEMM intervals ∩ hp span| / Σ hp spans must be
>= 0.8 x the process's realised on-fraction (GEMM_LIVENESS; summary row `be_busy_frac`, `duty_on_frac`, `be_valid`);
per-block `be_busy_frac` stays in results.csv (it depends on the duty-period phase, so it is not judged per block).
Sampler and onset reps with a cuBLAS be log `be_busy_frac` and `gemms_overlapping_span` per rep (descriptive, no
exclusion). Realised on-fraction (14l) =
Σ GEMM intervals / the be's GEMM run span (first GEMM start to last GEMM end), from the same device stamps, for
every duty (for duty 100 it is the be's own busy fraction, so the rule asks the be to be as busy inside the hp
span as it is on average); realised period = run span / off-phases. G4 for cuBLAS uses the GEMM intervals, not the
bracketing stamps. `pairs --selftest` checks the rule on synthetic intervals (no GPU); `--smoke` runs it.
Stamp kernels launched by the cuBLAS thread are counted (`stamps` per block, meta `liveness.stamp_kernels`).

Diagnostics (amendment 4 section 15, descriptive): `launches.csv` (every hp launch: block, phase, launch index,
cudaEvent ms, CTA-0 %smid for copy hp); after every solo and co block one thread in A times one ld.global.cg per
2 MiB page of the hp buffer (`page_tail_frac` = share > 900 cycles, `page_lat_med_cyc`); before the first block of
every cuBLAS-co-runner process a 5 ms confinement canary (spin_log, one block per SM of A, forced by dynamic shared
memory) runs alone and then while the be runs in B: CANARY_SMIDS asserts its SM ids are exactly A's (the only
canary exclusion, amendment 4c 17b); CANARY_SPAN (co / solo span ratio) is an INFO line, descriptive, because a spin
of fixed cycles measures clock change; the be's GEMM-equivalents/s during that canary is its solo rate
(meta `canary`), and `be_gemms_per_s` per co block its co rate. `analysis/pairs1/diagnostics.py` computes every
section-15 quantity with bootstrap CIs over processes (SHA256SUMS records its hash).

Signals: the SIGTERM/SIGINT handler only records the signal; the process checks it at safe points (between
blocks, reps and measurements, inside host waits), stops any be, resets persistence, writes meta and exits 128+sig.

## Outputs (per process directory)

- `meta.json`: args, cell, binhash, prereg (`c0a49bf` binding, `cbcf3ba`, `6c2267c`, `b8ca746`, `ba4deb4`, `104829f`, `c558c60`, `efa806c`, `2383da9`, `a8f7e06`, `c1ac7ba`), host, device name/UUID, SM
  ids per partition, clocks (attributes + k_spin probes, drift), l2CacheSize, persistingL2CacheMaxSize,
  accessPolicyMaxWindowSize, blas path, every GEMM (shape, path, algo id for lt, CPU error), cuBLASLt plans,
  be_window (requested/clamped bytes), wall<->globaltimer offsets, CUDA_VISIBLE_DEVICES and the runner's original
  value, nvcc/runtime/driver/cuBLASLt versions, grids, be/hp/persist/sampler settings, slowdown summary.
- `results.csv`: one row per block or rep (+ a `summary` row in sens/matched/real/gate_isolation). Units are in
  the names: `_ms` cudaEvent ms, `_gbps` 1e9 B/s (for cuBLAS be: nominal operand bytes x GEMMs / span), `_cyc`
  clock64 cycles, `_ns` globaltimer ns (absolute), `_MiB` 2^20 B, `duty_pct` %; `overlap`, `miss_frac`,
  `inwin_miss_share`, `slowdown` and `hit_ratio` are fractions. The persistence readbacks are `P_readback_A_MiB`
  and `P_readback_B_MiB`. `sm_cyc_per_ns` is the SM clock from a 1 ms k_spin in A right after each hp block,
  while the co-runner still runs (to tell clock effects from interference), and `sm_cyc_per_ns_B` the SM clock in B
  (4b 16c) from a 1-thread probe on B's second stream, launched after the be has signalled started (for chase, after
  its release stamp on that stream) and spinning until the hp block's closing stamp sets a mapped hp_done flag (2 s
  guard, `PROBE_B_GUARD` if hit); `probeB_t0_ns`, `probeB_t1_ns` are its globaltimer stamps and `probeB_cover` =
  |probe ∩ hp span| / hp span (0 when the be leaves no free slot in B, e.g. k_occupy at full occupancy: the probe
  then runs only after the be stops; it never blocks, the host reads it after the be has stopped). `hp_ms_clockcorr` = block median x its A clock / block 0's
  A clock; the summary row gives `slowdown` (raw), `slowdown_clockcorr`, `clock_ratio_A` and `clock_ratio_B` (median
  co / median solo). `be_window` is off or streaming.
- `samples.csv` (sampler/persist/onset): first 10 co reps, one row per hop: `rep,hop,smid,lat_cyc,t_ns,
  line_offset_bytes,class` (`t_ns` relative to be's first stamp; per-hop time = the walk span split in
  proportion to cumulative hop cycles; class hit/miss at 540). Never written for a rep whose be start is unset.
- Onset reps where the be's first stamp is after the walk's last hop (or never set) get `be_after_walk` = 1 in
  results.csv, write no samples, and are excluded from onset curves (amendment 3g).
- `asserts.txt`: PASS/FAIL/INFO lines. `gate.txt` (gates), `pair.json` (footprint_sweep).

Exit codes: 0 ok · 2 usage error / --out exists · 3 assert FAIL · 4 CUDA / CU / cuBLAS / cuBLASLt error.

## Runner

```
bash run_pairs.sh --tag TAG --budget-hours H [--smoke] [--bin PATH]      # TAG must contain `hostname -s`
bash run_pairs.sh --fake-test                                            # GPU-free self-test against fake_pairs.sh
qsub run_pairs.pbs                                                       # gpu02, 8.5 h budget, walltime 09:30:00
```
- gpuwatch (`gpuwatch.c`, card section 14i): built on first use (`gcc -O2 gpuwatch.c -I<cuda>/include -lnvidia-ml`,
  retried with `-L<cuda>/lib64/stubs`; the runner exits 6 if it cannot build it or open NVML). One watcher runs for
  the whole batch on every GPU the scheduler exposes, started before GPU selection and stopped in the EXIT trap. Every
  100 ms it writes each driver sample of `nvmlDeviceGetProcessUtilization` (`wall_ns gpu uuid pid uid smUtil memUtil
  sample_ts_us`), every 1 s the resident compute processes (`RESIDENT ...`), a heartbeat `HB`, NVML errors `ERR` (every line with a CLOCK_MONOTONIC column), and
  once the measured driver sampling interval `SAMPLE_PERIOD_US gpu value` (also copied to DONE.txt). Own (amendment
  4c 17c) = a pid the runner launched (the launch wrapper records its pid and /proc start time; `own_pids.txt`, and
  `pid`, `proc_starttime`, `gpu_index` in index.csv), matched by start time, or with start time 0 (process gone) within
  [start - 1 s, end + 5 s] of that process, whatever uid is reported; or the runner's uid. Foreign = anything else
  (uid -1 = unreadable = foreign for pids the runner did not launch). The file (`gpuwatch.txt` in the batch dir) holds other users' pids and
  numeric uids: it stays on the cluster and is never committed.
- GPU pick: over the last 60 s of watcher data, a candidate has no foreign sample with sm or mem > 0, no pid of ours
  resident, no watcher gap > 2 s or NVML error, AND dmon sm max 0 over the same 60 s (device-wide dmon is valid only
  here, when none of our processes run on it); lowest index wins. Candidates are limited to the GPUs in the original
  CUDA_VISIBLE_DEVICES when the scheduler set one. select.txt and runner.log list every GPU with its reasons. None ->
  re-check every 5 min up to the budget cap, then `NO_IDLE_GPU`.
- Label per process (card 14i), from the watcher over [process start - 10 s, process end + 10 s] of the GPU the
  process ran on (recorded at launch, 17c), computed no earlier than end + 11.5 s (17d: NVML sample lag up to
  0.8 s; GPU selection likewise waits 1.5 s after its window): CONTAMINATED if any
  foreign sample with sm > 0 or mem > 0; else UNWATCHED if a watcher gap > 2 s (or an NVML error) in the window; else
  TENANT_IDLE if foreign pids are resident (or sampled at 0); else CLEAN. pmon is kept per process as a secondary
  record only. Windows, durations, gaps and the budget are computed in CLOCK_MONOTONIC (`gpuwatch --now-mono`, the
  monotonic column of every watcher line; driver sample times converted at the poll); wall time is for humans only.
  record only. No sleep around processes (4b 16a): the next process starts as soon as one exits; each process is
  labelled once its window has passed (labels and reruns are applied in launch order; gates and smoke wait for their
  own label because the verdict needs it). Before every process, if the watcher has shown foreign activity on our
  GPU at any time, the runner waits for 30 s of foreign silence (at most 10 min, then re-pick and rerun the gates).
- Budget: the clock starts at runner start (`T0`), so the initial GPU wait and any re-pick count against
  `--budget-hours`; no process starts if elapsed + the longest process seen so far > budget. With 8.5 h the worst
  case ends by 8.5 h + one process overrun (timeout 300 s + 10 s kill + the 10 s label window), inside 09:30:00.
- Batch dir `$HOME/w50/pairs/runs/${TAG}_g${G}_YYYYmmdd_HHMM`; `index.csv` columns
  `cell,cycle,subdir,exit_code,label,duration_s,gpu_uuid,status,attempt,flags,pid,proc_starttime,gpu_index`
  (gpu_uuid / gpu_index: the GPU the process ran on). status: OK / ASSERT_FAIL /
  CUDA_ERROR / CRASH / TIMEOUT / NO_OUTPUT / USAGE / SKIPPED. label: CLEAN / TENANT_IDLE / CONTAMINATED /
  UNWATCHED. CONTAMINATED and UNWATCHED runs are rerun up to 3 times; 3 consecutive -> GPU re-pick (then the gates
  rerun before the next cell).
- Cycle 1 = the four gates (gate_cublas, gate_isolation, gate_primary, footprint_sweep), then every other cell
  shuffled; cycles 2+ = every non-gate cell shuffled (seeds in cycles.txt). `@PAIR@` below is replaced by the
  batch's pair.json; small/large cells are skipped if it is invalid.
- Gate verdicts (amendment 3a) come from the gate's own line, not the exit status: G2 from `INFO G2_GATE_PASS|FAIL`,
  G11 from `INFO G11_GATE_PASS|FAIL` (asserts.txt), pair validity from pair.json `"valid"`. G7 no longer triggers a
  gate rerun (4b 16c); a gate with no verdict (structural FAIL on 3 attempts, or still CONTAMINATED)
  counts as FAIL. After a mid-batch GPU re-pick, gate_cublas, gate_isolation and footprint_sweep are rerun on the
  new GPU before the next cell, and later cells use the new pair.json (more than 3 such re-gates stop the batch).
  gates.txt keeps every verdict.
- cuBLAS cells get flag `G2_FAIL` if G2 failed (they still run). If G11 fails, every slowdown cell
  (sens/matched/real) gets flag `G11_FAIL` and the batch stops after that cycle (cycle 1 unless a re-gate failed
  it later; DONE reason G11_FAIL; card section 13).
- After cycle 3: PILOT_REPORT.txt. Global stop only if > 20% of cycle 1-3 processes crash (CUDA_ERROR, CRASH,
  TIMEOUT, NO_OUTPUT) or fail asserts (the clock-drift stop is removed, 4b 16c).
- DONE.txt (reason, totals) is written on every exit path: normal end, budget, NO_IDLE_GPU (batch dir
  `${TAG}_gnone_...`), global stop, G11 stop and SIGTERM/SIGINT. The EXIT trap stops the watcher, then sends TERM
  to every remaining child of the runner (`pkill -P $$`) and reaps them.
- Amendment 4: the batch job loads `cuda/12.8` and writes `nvcc --version` into the PBS log (14h); the runner logs
  `command -v nvcc` and `ldd` of the binary and exits 6 if any library is "not found". Process owners (watcher and
  runner) are keyed by pid + process start time, never by pid alone (14i-b). After any re-pick the three gates
  rerun before any further attempt of any cell (the cell resumes at its next attempt number). The driver sample
  period per GPU (`SAMPLE_PERIOD_US`) is the labelling resolution. A gate verdict counts only if its process has
  no structural FAIL (G4_OVERLAP, SMIDS_DISJOINT, SPLIT_A, SPLIT_B); otherwise the gate reruns, up to 3 attempts
  (14k; the G7-only rerun is removed by 4b). `--smoke` defaults to `--budget-hours 1` and also runs `pairs --selftest`.

## Cell list

Gates (cycle 1, and again after a mid-batch re-pick) and 136 cells: sens 38, matched 22, real 42, sampler 25,
persist 3, onset 6.
The runner reads the `CELL` lines below (name, then exact args).

```
CELL gate_cublas --mode gate_cublas
CELL gate_isolation --mode gate_isolation
CELL gate_primary --mode gate_primary
CELL footprint_sweep --mode footprint_sweep
CELL sens_copy8_none --mode sens --hp copy8 --be none
CELL sens_copy8_occupy --mode sens --hp copy8 --be occupy
CELL sens_copy8_stream2 --mode sens --hp copy8 --be stream2
CELL sens_copy8_stream16 --mode sens --hp copy8 --be stream16
CELL sens_copy8_stream32 --mode sens --hp copy8 --be stream32
CELL sens_copy8_stream48 --mode sens --hp copy8 --be stream48
CELL sens_copy8_stream96 --mode sens --hp copy8 --be stream96
CELL sens_copy8_chase20 --mode sens --hp copy8 --be chase20
CELL sens_copy8_chase100 --mode sens --hp copy8 --be chase100
CELL sens_copy12_none --mode sens --hp copy12 --be none
CELL sens_copy12_occupy --mode sens --hp copy12 --be occupy
CELL sens_copy12_stream2 --mode sens --hp copy12 --be stream2
CELL sens_copy12_stream16 --mode sens --hp copy12 --be stream16
CELL sens_copy12_stream32 --mode sens --hp copy12 --be stream32
CELL sens_copy12_stream48 --mode sens --hp copy12 --be stream48
CELL sens_copy12_stream96 --mode sens --hp copy12 --be stream96
CELL sens_copy12_chase20 --mode sens --hp copy12 --be chase20
CELL sens_copy12_chase100 --mode sens --hp copy12 --be chase100
CELL sens_copy16_none --mode sens --hp copy16 --be none
CELL sens_copy16_occupy --mode sens --hp copy16 --be occupy
CELL sens_copy16_stream2 --mode sens --hp copy16 --be stream2
CELL sens_copy16_stream16 --mode sens --hp copy16 --be stream16
CELL sens_copy16_stream32 --mode sens --hp copy16 --be stream32
CELL sens_copy16_stream48 --mode sens --hp copy16 --be stream48
CELL sens_copy16_stream96 --mode sens --hp copy16 --be stream96
CELL sens_copy16_chase20 --mode sens --hp copy16 --be chase20
CELL sens_copy16_chase100 --mode sens --hp copy16 --be chase100
CELL sens_copy16_stream48_duty25 --mode sens --hp copy16 --be stream48 --duty 25
CELL sens_copy16_stream48_duty50 --mode sens --hp copy16 --be stream48 --duty 50
CELL sens_gemm512_none --mode sens --hp gemm512 --be none
CELL sens_gemm512_occupy --mode sens --hp gemm512 --be occupy
CELL sens_gemm512_stream2 --mode sens --hp gemm512 --be stream2
CELL sens_gemm512_stream16 --mode sens --hp gemm512 --be stream16
CELL sens_gemm512_stream32 --mode sens --hp gemm512 --be stream32
CELL sens_gemm512_stream48 --mode sens --hp gemm512 --be stream48
CELL sens_gemm512_stream96 --mode sens --hp gemm512 --be stream96
CELL sens_gemm512_chase20 --mode sens --hp gemm512 --be chase20
CELL sens_gemm512_chase100 --mode sens --hp gemm512 --be chase100
CELL matched_copy8_small_off --mode matched --hp copy8 --be small --pair @PAIR@ --persist off --P 24
CELL matched_copy8_small_real --mode matched --hp copy8 --be small --pair @PAIR@ --persist real --P 24
CELL matched_copy8_small_placebo --mode matched --hp copy8 --be small --pair @PAIR@ --persist placebo --P 24
CELL matched_copy8_large_off --mode matched --hp copy8 --be large --pair @PAIR@ --persist off --P 24
CELL matched_copy8_large_real --mode matched --hp copy8 --be large --pair @PAIR@ --persist real --P 24
CELL matched_copy8_large_placebo --mode matched --hp copy8 --be large --pair @PAIR@ --persist placebo --P 24
CELL matched_copy12_small_off --mode matched --hp copy12 --be small --pair @PAIR@ --persist off --P 24
CELL matched_copy12_small_real --mode matched --hp copy12 --be small --pair @PAIR@ --persist real --P 24
CELL matched_copy12_small_placebo --mode matched --hp copy12 --be small --pair @PAIR@ --persist placebo --P 24
CELL matched_copy12_large_off --mode matched --hp copy12 --be large --pair @PAIR@ --persist off --P 24
CELL matched_copy12_large_real --mode matched --hp copy12 --be large --pair @PAIR@ --persist real --P 24
CELL matched_copy12_large_placebo --mode matched --hp copy12 --be large --pair @PAIR@ --persist placebo --P 24
CELL matched_copy16_small_off --mode matched --hp copy16 --be small --pair @PAIR@ --persist off --P 24
CELL matched_copy16_small_real --mode matched --hp copy16 --be small --pair @PAIR@ --persist real --P 24
CELL matched_copy16_small_placebo --mode matched --hp copy16 --be small --pair @PAIR@ --persist placebo --P 24
CELL matched_copy16_large_off --mode matched --hp copy16 --be large --pair @PAIR@ --persist off --P 24
CELL matched_copy16_large_real --mode matched --hp copy16 --be large --pair @PAIR@ --persist real --P 24
CELL matched_copy16_large_placebo --mode matched --hp copy16 --be large --pair @PAIR@ --persist placebo --P 24
CELL matched_copy16_large_off_bewin --mode matched --hp copy16 --be large --pair @PAIR@ --persist off --be-window streaming
CELL matched_copy16_small_off_bewin --mode matched --hp copy16 --be small --pair @PAIR@ --persist off --be-window streaming
CELL matched_copy16_small_real_bewin --mode matched --hp copy16 --be small --pair @PAIR@ --persist real --P 24 --be-window streaming
CELL matched_copy16_large_real_bewin --mode matched --hp copy16 --be large --pair @PAIR@ --persist real --P 24 --be-window streaming
CELL real_copy16_gateup1_off --mode real --hp copy16 --be gateup1 --persist off --P 24
CELL real_copy16_gateup1_real --mode real --hp copy16 --be gateup1 --persist real --P 24
CELL real_copy16_gateup16_off --mode real --hp copy16 --be gateup16 --persist off --P 24
CELL real_copy16_gateup16_real --mode real --hp copy16 --be gateup16 --persist real --P 24
CELL real_copy16_down1_off --mode real --hp copy16 --be down1 --persist off --P 24
CELL real_copy16_down1_real --mode real --hp copy16 --be down1 --persist real --P 24
CELL real_copy16_down16_off --mode real --hp copy16 --be down16 --persist off --P 24
CELL real_copy16_down16_real --mode real --hp copy16 --be down16 --persist real --P 24
CELL real_copy16_gemm4096_off --mode real --hp copy16 --be gemm4096 --persist off --P 24
CELL real_copy16_gemm4096_real --mode real --hp copy16 --be gemm4096 --persist real --P 24
CELL real_copy16_prefill_gateup_off --mode real --hp copy16 --be prefill_gateup --persist off --P 24
CELL real_copy16_prefill_gateup_real --mode real --hp copy16 --be prefill_gateup --persist real --P 24
CELL real_gemm512_gateup1_off --mode real --hp gemm512 --be gateup1 --persist off --P 24
CELL real_gemm512_gateup1_real --mode real --hp gemm512 --be gateup1 --persist real --P 24
CELL real_gemm512_gateup16_off --mode real --hp gemm512 --be gateup16 --persist off --P 24
CELL real_gemm512_gateup16_real --mode real --hp gemm512 --be gateup16 --persist real --P 24
CELL real_gemm512_down1_off --mode real --hp gemm512 --be down1 --persist off --P 24
CELL real_gemm512_down1_real --mode real --hp gemm512 --be down1 --persist real --P 24
CELL real_gemm512_down16_off --mode real --hp gemm512 --be down16 --persist off --P 24
CELL real_gemm512_down16_real --mode real --hp gemm512 --be down16 --persist real --P 24
CELL real_gemm512_gemm4096_off --mode real --hp gemm512 --be gemm4096 --persist off --P 24
CELL real_gemm512_gemm4096_real --mode real --hp gemm512 --be gemm4096 --persist real --P 24
CELL real_gemm512_prefill_gateup_off --mode real --hp gemm512 --be prefill_gateup --persist off --P 24
CELL real_gemm512_prefill_gateup_real --mode real --hp gemm512 --be prefill_gateup --persist real --P 24
CELL real_copy16_gateup4_off --mode real --hp copy16 --be gateup4 --persist off
CELL real_copy16_gateup64_off --mode real --hp copy16 --be gateup64 --persist off
CELL real_copy16_gateup256_off --mode real --hp copy16 --be gateup256 --persist off
CELL real_copy16_gateup1_off_duty25 --mode real --hp copy16 --be gateup1 --duty 25 --persist off
CELL real_copy16_gateup1_off_duty50 --mode real --hp copy16 --be gateup1 --duty 50 --persist off
CELL real_copy16_gateup1_off_bewin --mode real --hp copy16 --be gateup1 --persist off --be-window streaming
CELL real_copy16_down1_off_bewin --mode real --hp copy16 --be down1 --persist off --be-window streaming
CELL real_copy16_gemm4096_off_bewin --mode real --hp copy16 --be gemm4096 --persist off --be-window streaming
CELL real_copy16_prefill_gateup_off_bewin --mode real --hp copy16 --be prefill_gateup --persist off --be-window streaming
CELL real_copy16_gateup1_real_bewin --mode real --hp copy16 --be gateup1 --persist real --P 24 --be-window streaming
CELL real_copy8_gateup1_off --mode real --hp copy8 --be gateup1 --persist off
CELL real_copy8_down1_off --mode real --hp copy8 --be down1 --persist off
CELL real_copy8_gemm4096_off --mode real --hp copy8 --be gemm4096 --persist off
CELL real_copy8_prefill_gateup_off --mode real --hp copy8 --be prefill_gateup --persist off
CELL real_copy12_gateup1_off --mode real --hp copy12 --be gateup1 --persist off
CELL real_copy12_down1_off --mode real --hp copy12 --be down1 --persist off
CELL real_copy12_gemm4096_off --mode real --hp copy12 --be gemm4096 --persist off
CELL real_copy12_prefill_gateup_off --mode real --hp copy12 --be prefill_gateup --persist off
CELL sampler_chase10 --mode sampler --be chase10
CELL sampler_chase16 --mode sampler --be chase16
CELL sampler_chase18 --mode sampler --be chase18
CELL sampler_chase20 --mode sampler --be chase20
CELL sampler_chase30 --mode sampler --be chase30
CELL sampler_chase100 --mode sampler --be chase100
CELL sampler_gateup1 --mode sampler --be gateup1
CELL sampler_gateup16 --mode sampler --be gateup16
CELL sampler_down1 --mode sampler --be down1
CELL sampler_down16 --mode sampler --be down16
CELL sampler_gemm4096 --mode sampler --be gemm4096
CELL sampler_prefill_gateup --mode sampler --be prefill_gateup
CELL sampler_small --mode sampler --be small --pair @PAIR@
CELL sampler_large --mode sampler --be large --pair @PAIR@
CELL sampler_gateup4 --mode sampler --be gateup4
CELL sampler_gateup64 --mode sampler --be gateup64
CELL sampler_gateup256 --mode sampler --be gateup256
CELL sampler_gateup1_duty25 --mode sampler --be gateup1 --duty 25
CELL sampler_gateup1_duty50 --mode sampler --be gateup1 --duty 50
CELL sampler_stream48_duty25 --mode sampler --be stream48 --duty 25
CELL sampler_stream48_duty50 --mode sampler --be stream48 --duty 50
CELL sampler_stream48_split8 --mode sampler --be stream48 --split-a 8
CELL sampler_stream48_split72 --mode sampler --be stream48 --split-a 72
CELL sampler_gateup1_split8 --mode sampler --be gateup1 --split-a 8
CELL sampler_gateup1_split72 --mode sampler --be gateup1 --split-a 72
CELL persist_P0 --mode persist --P 0
CELL persist_P10 --mode persist --P 10
CELL persist_P24 --mode persist --P 24
CELL onset_stream48 --mode onset --be stream48
CELL onset_chase100 --mode onset --be chase100
CELL onset_gateup1 --mode onset --be gateup1
CELL onset_down1 --mode onset --be down1
CELL onset_gemm4096 --mode onset --be gemm4096
CELL onset_prefill_gateup --mode onset --be prefill_gateup
```
