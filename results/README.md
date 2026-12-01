# results/: data index

Published data only. Every file here is free of usernames, hostnames-with-accounts and third-party
process data. Raw pulls and bulk archives are in `private/` (not in git); their checksums are listed
below so a released copy can be verified against what this repository's analysis used.

## In git

| Path | Contents | Produced by |
|---|---|---|
| `results_combined.tsv` | One row per old rev17 run: warm_delta, solo/coex p50, W band, persistence arms | Early rev17 analysis (see `docs/reports/REPO_REPORT.md` §5 for which values are superseded) |
| `h100_verify/cluster_pull_20261018/` | The 2026-10-18 W50 dataset: per-run `curve_gpu*_s*.csv` eviction curves, `cal_*.json` calibrations, `w50_*.txt` summaries | `src/h100_verify/h100_verify_rev17_w50build.cu`. Provenance: `README.md` and `README_W50_PROVENANCE.md` in that folder |
| `h100_verify/verify_w50_output.txt` | Reference output of `analysis/h100_verify/verify_w50.py` on the folder above | `analysis/h100_verify/verify_w50.py` |
| `h100_verify/smid_points.tsv` | g02 batch, one row per run × point: run, point index, stressor MiB, victim SM id (no header) | Extracted from g02 `points.tsv` files on the cluster (2026-10-30) |

## Outside git (`private/h100_verify/`)

Moved out of git on 2026-11-03. They had been committed in `be479fd`, and every one records the
operator's cluster account as file owner in its tar headers. Contents are otherwise free of
personal data (checked: no usernames, IPs or home paths in any member's text).

| File | Bytes | sha256 (first 16) | State | Members |
|---|---|---|---|---|
| `archives_20261030/g01s_raw.tgz` | 52,188,185 | `49a6cae98e4ec38e` | intact | 410: 82 s-arm runs × {RUN, stdout.log, points.tsv, evict_curve.csv, victim_path.u32} |
| `archives_20261030/g01v_raw.tgz` | 20,067,531 | `08d44477cb39436a` | intact | 300: 60 V-sweep runs × the same 5 files |
| `archives_20261030/g01_slim.tgz` | 50,317,761 | `110fcfbd9b157462` | intact | 3: `curves.tsv.xz`, `meta.txt`, `points_header.txt` |
| `archives_20261030/g01_slim.tar` | 39,780,352 | `dfba73afc62aa92b` | **truncated** | partial copy of `g01_slim.tgz`'s first member; redundant |
| `archives_20261030/g01v_pack.tgz` | 11,366,336 | `9c6126a0ed60524b` | intact | 3: `g01v_pack.txt.xz`, `g01v_meta.txt`, `pack.awk` |
| `archives_20261030/g02_floor.tgz` | 3,864,944 | `ac515f6484a6111a` | intact | 2: `g02_floor.txt.xz`, `g02_meta.txt` |
| `archives_20261030/g02_pack.tgz` | 14,123,008 | `6419a8d90b69b8cb` | **truncated** (gzip EOF) | re-pull from the cluster |
| `archives_20261030/results_1030_0824.tgz` | 4,455 | `6ff9899023a78937` | intact | 3 batch logs (g01s, g01v ×2) |
| `gate_verification/c4s_pull.tgz` | 109,681 | `1cd7d6a4bfd527ee` | intact | 8: gate-verification pull |

To publish these, re-pack with anonymised ownership and release them outside git (a GitHub release
or a Zenodo deposit with a DOI), then record the new checksums here:

```bash
tar --owner=0 --group=0 --numeric-owner -czf g01s_raw_anon.tgz <extracted-dir>
```
