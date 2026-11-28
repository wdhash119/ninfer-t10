---
name: c8-decode-is-gpu-bound-not-launch-bound
description: On 4xT10 Qwen3.8-27B at C8, host submission (launch chain / CUDA Graphs) is NOT the decode-round bottleneck - eager launch costs 25x more host us/round yet the round is unchanged - so per-round fixed cost must be attacked on the GPU side
type: fact
---

`--no-cuda-graph` is the free experiment that settles whether the decode round is limited by host
submission. Measured 2026-11-29 (`profiles/bench/t10-plan-20261127/matrix-g`, `matrix2-g`, two
interleaved rounds each, production q4lynn+q8mtp artifact, MTP3, AIME-8k fixture):

| point | aggregate tok/s | ms/round | engine `decode_host` us/round |
|---|---:|---:|---:|
| C8, CUDA Graphs on (production) | 321.0 / 322.6 | 7.0 / 7.0 | 1,247 / 1,251 |
| C8, `--no-cuda-graph` | 325.3 / 325.0 | 7.0 / 7.0 | **31,307 / 31,384** |
| C1, CUDA Graphs on | 92.5 / 93.0 | 21.7 | 3,161 / 3,108 |
| C1, `--no-cuda-graph` | 91.0 / 89.8 | 27.2 | 26,010 / 26,346 |

Host work per round grows **25x** (1.25 -> 31.3 ms/round) and the C8 round does not move at all - eager
is even 0.7-1.1% faster, which is inside the control scatter (see
[[t10-decode-c8-bandwidth-saturation]] for the +-8% cadence noise rule). At C1 the same change costs
~3% aggregate because there is no queue depth to hide submission behind: eager host 26 ms/round lands
just above the 21.7 ms GPU round, i.e. C1 is the only place where the launch chain is on the critical
path.

Consequence: the engine-reported `decode.host_exposed_seconds` (2.99 ms/round at one lane, 1.25 ms at
seven, all of it in the `program_submit` category - read it per point with
`profiles/bench/t10-plan-20261127/host_per_round.py`) is **latent, not exposed**, at C8. Anything whose
only effect is fewer/cheaper host submissions - more CUDA Graph coverage, fewer launches, moving work
out of the submit path - is worth about zero at production concurrency.

**Why**: two whole reasoning chains ("row-split loses because its launch chain is longer", "the round
has ~3 ms of host cost to reclaim") predicted the wrong sign. The queue depth of 8 lanes is what makes
submission free, and it is invisible unless host us/round is read next to ms/round.

**How to apply**: price a candidate decode lever against the GPU-side round budget
([[decode-round-cost-artifact-gap]]), not against host-side accounting or launch counts. Use the C1
points only as a sanity check on the GPU side. Related: [[tp-exchange-protocol-floor]],
[[t10-decode-c8-bandwidth-saturation]]
