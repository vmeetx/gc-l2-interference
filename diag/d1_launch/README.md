# d1_launch: which kernel D1 actually launches (DIAGNOSTIC, 2026-11-30)

Outside the harness. No src/pairs file is changed. The frozen binary is built from `git archive 77653ea src/pairs` and run unchanged. The task is in PROMPT.txt. Veer changed it on 2026-11-30: the job now runs as three sequential steps instead of one chain, and nsys is no longer run.

## When to submit
Only after E1 and MECHC have reported, with waitfree disarmed. Submit one step at a time, and only after Veer's GO.

## Steps (`d1_launch.pbs`, one step per submission, node pinned)
| step | runs | PASS condition |
|---|---|---|
| 1 | `d1_launch --ctx plain --sms 92 --calls 10` | `d1_join check plain` passes |
| 2 | `d1_launch --ctx green --sms 92 --calls 10` | `check green` passes, and green B's ctx id differs from step 1's plain ctx id (otherwise UNATTRIBUTED) |
| 3 | 77653ea harness binary, cell `t0_gateup1_B` (pilot_cells.md:3), with `CUDA_INJECTION64_PATH=cupti_inject.so` | SASS gate passes, `check harness` passes, and `compare` against step 2 gives MATCH |

How the steps run:
- Steps 2 and 3 use the newest PASS output of the previous step on the same node. Without one, they FAIL.
- Each step runs the in-job P6 refusal and the GPU picker first, and records the driver version.
- The last line of each step is `STEP<N> PASS` or `STEP<N> FAIL <reason>`. It appears in the PBS log and in STEPS.txt.
- PBS does not pass arguments to a submitted script, so qsub supplies `DIAG_STEP`/`DIAG_NODE` through `-v`. `bash d1_launch.pbs --step N --node gpuNN` is the same thing as a direct call.

## Files
- `d1trace.h`: two CUPTI routes, both always on. ACT is activity CONCURRENT_KERNEL. CB is driver callbacks at cuLaunchKernel(Ex), plus GREENCTX lines.
- `d1_launch.cu`: standalone D1. Copied lines are cited against ref/*_77653ea.*.
- `cupti_inject.cu` → `cupti_inject.so`: loaded into the unchanged harness binary. This is the ground truth.
- `d1_join.py`: the checker (`--selftest`).
  - Output is `LAUNCH node= route=activity|callback[_harness] ctx= call= name= grid= block= regs= smem_static= smem_dyn= dur_ns= ctx_id= green_ctx_id=`, one line per launch per route (PROMPT.txt format).
  - ROUTE_DISAGREE stops the step.
  - `ROUTE_MISSING route=callback` stops the step.
  - `ROUTE_MISSING route=activity` is reported with its context, and the step continues on the callback route.
  - The step also fails on UNATTRIBUTED or FIELD_INSANE.
  - `step2ctx` is the step 2 context check. `compare` gives MATCH or MISMATCH, naming the fields that differ.
- `pairs_77653ea_src.tgz`: `git archive 77653ea src/pairs`, sha256 8bdc26b51336bbc30917577b3a4ed4caafada923b30527aaa1044d322f22cb6c.
- `harness_ref.txt`: **Veer supplies this, per node.**
  - Required: `sass_sha256 <node> <64 hex>`.
  - Optional: `binhash <node> <16 hex>`, checked when present.
  - Also `source <node> <where from>`.
  - The value comes from the `sass_sha256` line that run_gated.pbs:50 writes into a 77653ea MANIFEST on that node.
- `PROMPT.txt`: the task as given.

## Why concurrent load does not affect kernel choice (INFERRED)
- cuBLAS chooses the kernel on the host, before launch. Its inputs are the problem description (op, m/n/k, dtypes, compute type, leading dimensions, alignment), the device and context properties (including the current context's SM count) and the workspace size.
- Utilisation from other kernels is not one of those inputs.
- So k_hold in A cannot change D1's kernel. The 92-SM green context can, and that is what step 1 vs step 2 tests.
- Step 3 checks this directly: the harness runs with load, step 2 runs without, and the two are compared (MATCH/MISMATCH).
- The idle-GPU picker keeps dur_ns clean. It is not there for kernel choice.

## Deploy: archive of Veer's commit only
`tools/deploy.sh` is not used. It builds the PAIRS2 pilot dir: it needs `pairs2_<COMMIT>.tgz` and the 13-file 6c22a36 reference, and its preflight is for `run_pilot.pbs`. Running it on this folder would fail or do the wrong thing. The steps below keep its pattern (git archive, then one scp, then sha256 on both ends) without changing tools/.

1. PowerShell, laptop, after Veer commits diag/d1_launch (including harness_ref.txt and pairs_77653ea_src.tgz):
```powershell
git -C <DRIVE>\Research\GCpaper\_private\wt_wave1b archive -o <DRIVE>\Research\GCpaper\_private\wt_wave1b\diag_d1_launch.tgz HEAD diag/d1_launch
```
```powershell
git -C <DRIVE>\Research\GCpaper\_private\wt_wave1b rev-parse --short HEAD
```
```powershell
(Get-FileHash -Algorithm SHA256 <DRIVE>\Research\GCpaper\_private\wt_wave1b\diag_d1_launch.tgz).Hash.ToLower()
```
```powershell
scp <DRIVE>\Research\GCpaper\_private\wt_wave1b\diag_d1_launch.tgz mgmt01:~/w50/
```
2. Bash on mgmt01. The printed sha256 must equal the laptop value. Then extract:
```bash
sha256sum ~/w50/diag_d1_launch.tgz
```
```bash
mkdir -p ~/w50/diag_d1_launch && tar -xzf ~/w50/diag_d1_launch.tgz -C ~/w50/diag_d1_launch --strip-components=2 && ls ~/w50/diag_d1_launch
```

## Submit (bash on mgmt01): one step at a time, after GO. Each step on both nodes; wait for PASS before the next step.
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu01 -l walltime=00:30:00 -v DIAG_STEP=1,DIAG_NODE=gpu01 d1_launch.pbs
```
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu02 -l walltime=00:30:00 -v DIAG_STEP=1,DIAG_NODE=gpu02 d1_launch.pbs
```
Steps 2 and 3 use the same lines with `DIAG_STEP=2` and `DIAG_STEP=3`:
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu01 -l walltime=00:30:00 -v DIAG_STEP=2,DIAG_NODE=gpu01 d1_launch.pbs
```
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu02 -l walltime=00:30:00 -v DIAG_STEP=2,DIAG_NODE=gpu02 d1_launch.pbs
```
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu01 -l walltime=00:30:00 -v DIAG_STEP=3,DIAG_NODE=gpu01 d1_launch.pbs
```
```bash
cd ~/w50/diag_d1_launch && qsub -l select=1:ncpus=4:ngpus=1:mem=16gb:host=gpu02 -l walltime=00:30:00 -v DIAG_STEP=3,DIAG_NODE=gpu02 d1_launch.pbs
```

## Outputs: ~/w50/diag_d1_launch/out_<node>_step<N>_<jobid>/
- STEPS.txt: p6, previous step dir, driver, pick (uuid prefix), sub-step rcs, verdict tails, `STEP<N> PASS|FAIL`.
- Step 1/2: launch_<ctx>.out (raw), join_<ctx>.out (LAUNCH lines and verdicts), cublaslt_<ctx>.log, cublas_<ctx>.log. Step 2 also has step2ctx.out.
- Step 3: sass_dump.txt, harness_trace.txt, join_harness.out, compare.out, cublaslt_harness.log, cublas_harness.log, proc_inject/.
