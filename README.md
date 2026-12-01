# Counter-free measurement of L2-cache interference on NVIDIA H100

> **Snapshot.** This repository is a single-commit public snapshot of private commit `900eeb8`
> (branch `wave1b-plumbing`), dated 2026-12-02. Raw cluster logs, session captures, tarballs and
> agent notes are left out. Local paths and account names are redacted as `<HOME>`, `<DRIVE>` and
> `<user>`. Links to excluded files (e.g. `audit/`, `private/`) will not resolve.
>
> **Requirements.** NVIDIA H100 SXM5 (sm_90), CUDA 12.8 toolkit (`nvcc`, `cuobjdump`), Linux
> with PBS for the cluster scripts, Python 3.9+ with the packages in `requirements.txt`.
> **License:** not yet chosen; all rights reserved until a LICENSE file is added.


I have spent WAYYYY too much of my life in this... okay now help me break it apart so i can steelman it 
Also i want to preface this 
1) AI generated .md's in this project havent been cleaned up yet, i only recently did figure out a much better way to collect and use information
2) If you want to follow progress of this project its probably much better to either understand the commits themselves or the research blog since thats directly written from me and i read from primary sources. I was so naive in early on this project and theres PLENTY thats just vague wrong useless from .md's here, which is why i myself refer to physical notebooks

**Question.** When two kernels share an NVIDIA H100 SXM5 (sm_90, 132 SMs, 50 MiB L2 in two
partitions), how much of a latency-sensitive kernel's L2-resident working set does a co-running
kernel evict, as a function of the co-runner's footprint? The headline quantity is **W50**: the
stressor footprint (MiB) at which half of the victim's timed accesses miss L2.

**Constraint.** No profiler or hardware counters are available on the cluster. Every number comes
from in-kernel timing (`clock64` per access, `%globaltimer` per window). Classification into
L2 hit / remote-partition hit / HBM miss is by latency alone.

**Status (2026-11-03): working research record, not a publishable result yet.** The instrument
and its known defects are documented; the open items between here and a defensible measurement are
tracked in the local audit (`audit/`, not in git) and summarised in
[`docs/reports/REPO_REPORT.md`](docs/reports/REPO_REPORT.md) §7 and §9.

---

## The instrument in one paragraph

A single-thread **victim** (`k_concurrent_hops<<<1,32>>>`, only thread 0 works) performs a dependent
pointer chase over a V MiB buffer (default V = 20) and times 4096 consecutive hops with `clock64`
around each `ld.global.cg`. A **stressor** (`k_stressor<<<66,128>>>`) chases a random single-cycle
permutation of S MiB, for S = 2.5 … 100 MiB in 13 ascending levels, released together with the
victim by a host-set go flag. A hop is a miss when its latency exceeds the L2/HBM midpoint; the
eviction curve versus S gives W50. Source:
[`src/h100_verify/h100_verify_rev17w.cu`](src/h100_verify/h100_verify_rev17w.cu); an annotated
walk-through of its parent build is in [`docs/methods/`](docs/methods/).

## Repository layout

| Folder | Holds | Notes |
|---|---|---|
| [`src/`](src/) | Code that runs on the GPU, and the scripts that launch it | [`src/h100_verify/README.md`](src/h100_verify/README.md) gives the harness lineage |
| [`analysis/`](analysis/) | Host-side analysis: turns run output into numbers | Python (numpy only) + one C++ checker; never touches a GPU. [`analysis/README.md`](analysis/README.md) |
| [`results/`](results/) | Measured data that is safe to publish, with provenance | [`results/README.md`](results/README.md) is the data index and checksum manifest |
| [`docs/`](docs/) | Methods, round-by-round findings, audit reports | [`docs/README.md`](docs/README.md) gives the reading order |
| [`archive/`](archive/) | Superseded code and data, kept for provenance | Not maintained; see [`archive/README.md`](archive/README.md) |
| `private/` | Raw cluster pulls and bulk archives | **gitignored** except its README: may contain usernames or third-party activity |
| `audit/` | Running audit: open items and the plan to a defensible result | **gitignored**, local working notes |

## Harness revisions

| File | Role | sha256 (first 16) |
|---|---|---|
| `src/h100_verify/h100_verify_rev17_w50build.cu` | Exact source of the 2026-10-18 W50 data (frozen) | see `results/h100_verify/cluster_pull_20261018/README_W50_PROVENANCE.md` |
| `src/h100_verify/h100_verify_rev17w.cu` | **r6**: logging patch; source of the gated binary `w6` | `12c922919f6c51da` |
| `src/h100_verify/h100_verify_rev17w_r7.cu` | **r7**: opt-in extensions (seeds, stamps, F24 switches, real-kernel co-runners). Not yet compiled or gated | `61ffe1cbf20597ce` |

The r6 file keeps its historical name because `src/h100_verify/scripts/run_w50.sh` hashes it by
that name on the cluster.

## Reproducing a run

Build (on the cluster, sm_90):

```bash
SHA=$(sha256sum h100_verify_rev17w.cu | cut -c1-16)
nvcc -O3 -arch=sm_90 -DNO_GREEN -DSRC_SHA=\"$SHA\" h100_verify_rev17w.cu -o w6
```

One gated W50 run (the "w6 arguments"), through the labelled runner, which records an
`nvidia-smi pmon` window and a CLEAN / TENANT_IDLE / CONTAMINATED label. The runner works from
`~/w50` on the cluster, so copy `src/h100_verify/scripts/w50run.sh` there first:

```bash
G=0 bash ~/w50/w50run.sh one s1 none ~/w50/w6 \
    --victim-mb 20 --w50-only --w50-log --w50-repeat 1 --outdir out --stop-flag-device
```

Analysis of a set of run directories (each holding `out/evict_curve.csv`):

```bash
bash analysis/cluster/make_an.sh        # writes ~/w50/an/an_*.py (read-only analysis scripts)
python3 -I ~/w50/an/an_w50.py ~/w50     # eviction and W50 per arm; see analysis/README.md
```

Offline checks on the published data in `results/` run from any directory, for example
`python analysis/h100_verify/verify_w50.py`.

## Data policy

Derived, publishable data lives in `results/` with a checksum manifest. Raw cluster pulls and bulk
archives live in `private/` and are never committed: `nvidia-smi` captures name other users, and
tar headers record the operator's cluster account. Bulk data intended for publication should be
re-packed with anonymised ownership and released outside git (see `results/README.md`).

## Licence and citation

Not yet chosen. Until a licence is added, all rights are reserved by the author.
