# External victim sources (not vendored)

Cloned into `<DRIVE>\kernel\ext\`, which is gitignored. This file records what was fetched so the
tarball shipped to the cluster is reproducible; the sources themselves are not committed.

| repo | URL | commit checked out |
|---|---|---|
| cuda-samples | https://github.com/NVIDIA/cuda-samples.git | `5443602d89ed99aede2e4b7bf329daddeadb320e` (`--depth 1`, default branch) |
| gpu-util-interference | https://github.com/eth-easl/gpu-util-interference.git | `af1fa50224fe41edc3aeb8b661b81d3733152ce0` |

`gpu-util-interference` was checked out at `af1fa50` as instructed; the short hash resolves to the
full value above.

## FDTD3d

Located with `Get-ChildItem -Recurse -Directory -Filter FDTD3d`. Exactly one match:

```
<DRIVE>\kernel\ext\cuda-samples\cpp\5_Domain_Specific\FDTD3d
```

## Tarball

`<DRIVE>\kernel\ext\src_ext.tgz`, 1.3 MB, relative paths preserved, built with
`tar -czf src_ext.tgz -C <DRIVE>\kernel\ext <members>`:

- `cuda-samples/cpp/5_Domain_Specific/FDTD3d`
- `cuda-samples/Common`
- `gpu-util-interference`

sha256 `4A88160F1BD47A789705BF3B46292F6D8D13B617E6DE34A239B047B5273C6F8E`
