# Provenance of the rev17 W50 curves in this folder

Status: INFERRED where marked. Written 2026-10-22 during the repo cleanup.

- **Source that produced the data:** `h100_verify_rev17_w50build.cu` (a copy of `h100_verify_rev17.cu` from this folder, made 2026-10-22 from the cluster pull). git blob hash: `99ad9f5bc3ebc24d4b5f37515bbd2560b2b0053f`. Verified identical to `old runs/cluster_pull_20261018/h100_verify_rev17.cu` (blob `99ad9f5bc3ebc24d4b5f37515bbd2560b2b0053f`).
- **Repo rev17 is NOT the data source.** `interference/formal/h100_verify/h100_verify_rev17.cu` (blob `b7ab7d0b0ee612b8b45508104c34a77904577cc8`) differs by 144 changed lines.
- **Build (FACT, from logs):** `Build: Oct 18 2026 12:36:57  NO_GREEN=yes` in every `rev17_*.log`.
- **Node (INFERRED):** `gpu02`. Basis: rev15/rev16 log names contain `gpu02`. The rev17 logs record only the CUDA device index (names `gpu2`, `gpu5`, `gpu7`). To be confirmed by the operator.
- **GPU index mapping (FACT, from file names):** `gpu2`, `gpu5`, `gpu7` are the CUDA_VISIBLE_DEVICES indices used in each run.
- **warm_delta per run:** see `warm_delta_by_run.tsv` in this folder.
