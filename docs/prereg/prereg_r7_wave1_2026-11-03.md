# Pre-registration: r7 wave 1 (2026-11-03)

**Registered in the commit that adds this file.** A commit cannot contain its own hash; get it with
`git log --diff-filter=A --format=%H -- docs/prereg/prereg_r7_wave1_2026-11-03.md`.
Parent commit: `2c2d111`. Written before any r7 or r7.2 data exists.

Locked artefacts (sha256, first 16 hex):

| File | sha256 |
|---|---|
| `src/h100_verify/h100_verify_rev17w_r7_2.cu` | `16dc746e1ddac3d3` |
| `analysis/report_2026-11-03/report_data.py` | `5dc20e5a7c4554e4` |
| `src/h100_verify/scripts/gate_r7.sh` | `8b4ff5564cbe1fb8` |
| `src/h100_verify/scripts/autorun2.sh` | `2f36d7670dc7152f` |
| `src/h100_verify/scripts/argsets_w1.txt` | `ccce10b887f5b228` |

## Binary

r7.2 (source `16dc746e1ddac3d3`), built by `gate_r7.sh static`. Its binary hash is recorded here after the
build: `TBD (record after gate_r7.sh static)`.

## Analysis lock

Hops h > 0; stalls > 5000 cyc dropped; miss = latency > 540 cyc; W50 = linear first upward 0.5 crossing over
the coarse levels, floor excluded. Scored by `report_data.py` (`5dc20e5a`), with bootstrap over processes.
The unit of replication is the process.

## State rule

Per GPU, the cut is at the largest empty gap in warm_delta among that GPU's processes. A state is assigned only
when that GPU has at least 8 processes.

## Seeds (def, seed1-3)

If the spread of per-chain mean W50 is ≤ 0.2 MiB, W50 is chain-robust. A spread of 0.2–0.4 MiB means W50 is
reported per chain. A spread > 0.4 MiB means W50 is chain-dependent and is reported as a distribution.
Overdispersion beyond binomial is expected.

## pe1 vs def

Stressor rate within ±5% and W50 within ±0.2 MiB. If not, the variant kernel perturbs the measurement, and every
variant result is reported relative to pe1 only.

## pe1ts vs pe1

The slow (≥ 900 cyc, s-arm population) fraction at 2.5 MiB is < 0.002, and the s-arm stressor rate rises ≥ 2×.
If the rate does not rise, the stressor is not atomic-bound. If the slow fraction stays, the atomics are not the
slow population's cause.

## stamp

Hi-state processes log fewer stressor rounds in the first quarter of the victim window than lo-state processes
on the same GPU.

## Deciles (existing data; run only after this commit)

Within a process, with home class held fixed: eviction flat after decile 1 (±0.01) means LRU-like; a monotone
rise means non-LRU.

## Wave 2 (registered as questions only)

- fma gives eviction ≈ 0.
- The copy stressor's saturation time (no number given).

## Constraints

Never use `--chain-seed 0` (it equals seed 1). V = 20 only. No `--w50-realloc`.
