# docs/: reading order

| Order | Document | What it gives you |
|---|---|---|
| 1 | [`reports/REPO_REPORT.md`](reports/REPO_REPORT.md) | The standing audit: hypotheses H1–H12, findings by severity (§7), publication readiness per claim (§9) |
| 2 | [`methods/h100_verify_rev17_w50build_ANNOTATED.md`](methods/h100_verify_rev17_w50build_ANNOTATED.md) | Line-by-line walk-through of the harness that produced the W50 data |
| 3 | [`findings/cc_bundle_round7.md`](findings/cc_bundle_round7.md) | Rounds 6–7: the A/B regime, giant stalls, placement (Jaccard ≥ 0.987), the process-state sweep |
| 4 | `../results/h100_verify/cluster_pull_20261018/README.md` | Per-run provenance of the 2026-10-18 dataset |

## Folders

- `methods/`: how the instrument works.
- `findings/`: what each investigation round established, with finding IDs (F18, F24, F81, F106, …).
- `reports/`: audits of the repository and its claims.

These documents are dated snapshots. File paths inside them refer to the layout at the time of
writing; for example `tools/` is now `analysis/` and `interference/formal/` is now `src/` or
`archive/`. The repository layout is described in the top-level `README.md`.
