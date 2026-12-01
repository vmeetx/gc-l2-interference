# REPORT d1_launch rework (2026-11-30). Not run, not committed. STOP.

## 0. Prompt file
`claude/cc_d1_launch_record_prompt_2026-11-30.txt` was not found under <DRIVE>\Research\GCpaper or the user profile. Everything here is built from the points in your NOT GO message. If that file says more than the message, the work needs re-checking against it.

## 1. Timing
README §"When to submit": submit only after E1 and MECHC have reported, with waitfree disarmed. Nothing has been submitted.

## 2. Routes
- d1trace.h:89-102: the activity route and the callback route are both enabled every run. A route that CUPTI refuses prints CUPTI_REFUSED, and d1_join reports ROUTES_SINGLE, which counts as a failure.
- cupti_inject.cu is loaded through CUDA_INJECTION64_PATH into the unchanged pairs_77653ea binary. It is the ground truth (d1_launch.pbs harness_inject step).
- nsys runs last and is secondary.

## 3. What --mode t0 does (ref/pairs_77653ea.cu)
- 1896-1899: mode_t0 means "cuBLAS be alone (B or ALL via --be-ctx), no hp". It calls setup_be(be, arg("be"), 100).
- 764: beP() = g.P.B unless --be-ctx all.
- 853-857: BE_GEMM calls gemm_setup(b.gw, beP(), ...) with the gateup1 shape. 294-299 give M=1, N=28672, K=4096.
- 1909-1914 and 1089-1098: gemm_time_ms → gemm_run → gx_matmul, the same cublasGemmEx that d1_launch.cu:97-98 copies.
- 1900 and 1211: k_hold occupies A.
- ctx_77653ea.cuh:89: B is the remainder, 132 − 40 = 92 SMs.

**Confirmed:** t0_gateup1_B (pilot_cells.md:3, `--mode t0 --be gateup1 --reps 8`) runs D1 in partition B on 92 SMs at the claim-cell shape. There was no reason to switch cells.

## 4. Checks that can fail (d1_join.py; selftest 9/9 PASS)
- **UNATTRIBUTED** in these cases:
  - green B's ctx id equals the primary id or A's id;
  - B's SM count ≠ 92;
  - any D1 launch is outside B (green), outside the primary context (plain), or outside a 92-SM GREENCTX (harness).
- **ROUTE_DISAGREE**: the two routes differ on name, grid, block or regs for any joined launch. It exits with rc 3 and the job stops.
- **ROUTE_MISSING**: a record has no partner in the other route. The one exception is the harness's tail lost at _Exit, which is counted.
- **FIELD_INSANE** if any of these fail:
  - grid/block ≥ 1;
  - threads ≤ 1024;
  - regs between 1 and 255;
  - smem ≥ 0 and ≤ 228 KiB;
  - dur > 0;
  - name present;
  - every call has a D1 launch.
- **SASS gate** (pbs): prints binhash and the full `cuobjdump -sass` sha256, and FAILs unless that hash equals `harness_ref.txt`'s sass_sha256. **You need to supply harness_ref.txt** from 77653ea's MANIFEST. Without it the job fails by design.
- **In-job P6**: qstat of our own jobs on DIAG_NODE, excluding this job. If any is R or Q, the job refuses. No usernames are written.
- **compare**: green vs harness gives MATCH or MISMATCH, and a MISMATCH fails the job. Plain vs green is recorded as a finding and does not fail the job.

## 5. Picker and load
The GPU picker is kept. README has a section on why load does not change kernel choice (INFERRED). The green-vs-harness compare tests that claim empirically.

## 6. Verification done
- Local nvcc 12.6 compiles d1_launch and cupti_inject.so with rc=0 and no warnings. InitializeInjection is exported.
- One fix was needed: d1trace.h no longer includes generated_cuda_meta.h a second time.
- `bash -n d1_launch.pbs` passes.
- Not verified: anything on H100 or CUDA 12.8 (nothing has been run).

## Next
- Supply harness_ref.txt.
- GO after E1 and MECHC report.

## 7. Round 2 (PROMPT.txt saved verbatim alongside)
1. SASS: harness = run_gated.pbs:48-51 at 77653ea (`git show 77653ea:src/pairs/run_gated.pbs`): CUOBJ from nvcc bin dir (:78), `"$CUOBJ" -sass "$BIN" > sass_dump.txt`, rc 0 + non-empty, `sha256sum < sass_dump.txt | cut -c1-64`. d1_launch.pbs now runs exactly that (same build line as :83). harness_ref.txt is per node: `sass_sha256 <node> <hex>`, `binhash <node> <16hex>` (optional; checked when present), `source <node> <where>`.
2. ROUTE_MISSING rule (d1_join.py check): callback-only launch or activity refused -> `ROUTE_MISSING route=activity ctx=.. ctx_id/ctx_sms ..` reported, check continues on callback route. Activity-only launch or callback refused -> `ROUTE_MISSING route=callback (STOP)`, rc!=0, job stops. ROUTE_DISAGREE rc=3, stops. Selftest 12/12 PASS (4 new cases).
3. Report-back per node: STEPS.txt records driver version (toolchain line), GPU uuid prefix, binhash, sass_sha256; nsys secondary steps (profile/export/nsys_extract) are in the job; zero kernels in nsys = "nsys saw no kernels (known issue)", not MISMATCH. The table rows node x source get filled from join_*.out + nsys_extract.out after the run.

## 8. Gaps vs PROMPT.txt (not yet built; need your call)
- LAUNCH lines: PROMPT wants one line per route with node= route=; join emits one merged line (route=both/act/cb), no node=.
- Watcher label (CLEAN/TENANT_IDLE/CONTAMINATED) at start and end: not recorded.
- Picker: own rule, not the harness picker (PROMPT + CLAUDE.md want the harness rule).
- File name: PROMPT says diag_d1_launch.pbs; mine is d1_launch.pbs.
- Deploy: PROMPT wants git archive of your commit -> scp -> sha256 both ends -> tools/deploy.sh; README still has plain scp.
- cupti_inject runs both routes (PROMPT: callback only, route=callback_harness); superset, flagged.
- Stop condition "injection ignored/conflicts with watcher": only the empty-trace check exists.

## 9. Round 3: sequential steps (Veer 2026-11-30)
- d1_launch.pbs is now one step per submission (`--step 1|2|3 --node`, or qsub -v DIAG_STEP/DIAG_NODE because PBS passes no script args). Output: out_<node>_step<N>_<jobid>/, last line `STEP<N> PASS|FAIL <reason>`. Steps 2/3 need the newest PASS of the previous step on the same node.
- Step 2 condition: d1_join step2ctx, green B ctx id != step 1 plain ctx id, else UNATTRIBUTED. CUPTI ids are per process, so this cross-process test can pass or fail by coincidence (INFERRED); the in-process check (B != primary, B != A, B sms 92) still runs.
- Step 3: SASS gate (per-node harness_ref.txt) -> harness with cupti_inject.so -> stops if the injection wrote no RUN line (PROMPT stop condition) -> check -> compare vs step 2.
- nsys run removed; nsys_extract.py moved to _moved/2026-11-30/ (MOVES.log).
- Gap closures built: LAUNCH lines now one per launch per route with node= and route=activity|callback[_harness] (PROMPT format). Deploy: git archive of Veer's commit -> one scp -> sha256 both ends (README). tools/deploy.sh NOT used: it is PAIRS2-pilot-specific (pairs2_<COMMIT>.tgz, 13-file 6c22a36 ref); changing tools/ was out of scope.
- Selftests: d1_join 17/17 PASS; scratch/pbs_selftest.sh (stubbed, no GPU/PBS) 10/10 PASS: s1 pass, s2 without s1, s2 same ctx UNATTRIBUTED, s2 pass, s3 without s2, no ref, SASS mismatch, injection ignored, MISMATCH grid, MATCH.
- Still open from section 8: watcher label, harness picker rule, file name diag_d1_launch.pbs, watcher-conflict stop condition.
