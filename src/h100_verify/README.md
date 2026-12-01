# src/h100_verify: the measurement harness

Single-translation-unit CUDA harness for counter-free L2 interference measurement on H100 (sm_90).
Compiled and run only on the cluster; nothing here is compiled locally.

## Lineage

| File | What it is | Status |
|---|---|---|
| `h100_verify_rev17_w50build.cu` | Exact source that produced the 2026-10-18 W50 curves in `results/h100_verify/cluster_pull_20261018/` (git blob `99ad9f5b…`, see `README_W50_PROVENANCE.md` there) | Frozen. Do not edit |
| `h100_verify_rev17w.cu` | **r6.** rev17_w50build plus logging (`--outdir`, `--w50-only`, `--w50-log`, `--w50-repeat`, `--stop-flag-device`, `--victim-hops`). Every flag opt-in. Source of the gated binary `w6` | Gated; sha256 `12c922919f6c51da` |
| `h100_verify_rev17w_r7.cu` | **r7.** r6 plus opt-in `--chain-seed`, `--stressor-seed`, `--dup-first-level`, `--stressor-stamp-every`, `--flag-poll-every`, `--ts-atomics-off`, `--flag-offset`, `--stressor-kind {chase,copy,gemv,fma}`. All 19 r6 kernels byte-identical in source | Not compiled, not gated; sha256 `61ffe1cbf20597ce` |

Older revisions (rev08–rev17) are in `archive/h100_verify_old_revs/`. `rev17.cu` there is **not**
the W50 source: it differs from `rev17_w50build.cu` by 144 lines.

## Build

```bash
SHA=$(sha256sum h100_verify_rev17w.cu | cut -c1-16)
nvcc -O3 -arch=sm_90 -DNO_GREEN -DSRC_SHA=\"$SHA\" h100_verify_rev17w.cu -o w6
# r7: same command on h100_verify_rev17w_r7.cu; add -DWITH_CUBLAS ... -lcublas only for --stressor-kind gemv
```

The SHA is baked into the binary and printed on the first line of every run, so a run's stdout
identifies its source.

## Folders

| Folder | Contents |
|---|---|
| `scripts/` | Cluster runners. `w50run.sh` (labelled runs with an `nvidia-smi pmon` contamination window; modes `wake`, `knownbad`, `f18`, `c4r`, `one`), `run_w50.sh`, `run_gated.sh`, `batch_round7.sh`, `batch_round8.sh`, `extract_results.sh`. They expect to live in `~/w50` on the cluster |
| `probes/` | Small standalone probes: `gt_resolution_probe.cu` (`%globaltimer` resolution), `xor_probe_working.cu` (L2 address-hash probe used before `src/xor_probe_v2/`) |
