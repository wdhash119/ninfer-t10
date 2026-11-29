---
name: prefill-is-exclusive-not-saturated
description: On T10 4xTP, prefill runs one-at-a-time across the whole TP group — aggregate prefill is flat at ~920 tok/s from C1 to C4 at 128K while a single prefill uses only ~19% of tensor-core peak, so P2-5 mixed batching has a real ~2x ceiling and --concurrent-prefill does not mean prefill+prefill overlap
type: project-fact
---

Measured 2026-11-29 on production shape (128K prompt, 32 decode tokens, distinct per-lane prompts so no
reuse inflation; `matrix-aa2-c128`):

| concurrency | computed per request | aggregate prefill | TTFT mean |
|---:|---:|---:|---:|
| 1 | 130,048 | 931 tok/s | 139.5 s |
| 2 | 130,060 | 922 tok/s (**1.0×**) | 217.2 s |
| 4 | 130,060 | 873 tok/s (**0.94×**) | 405.1 s |

Two concurrent prefills buy exactly one prefill's throughput, and four are 6% worse than perfect
serialization. The TTFT ladder (139.5 / 217.2 / 405.1) matches strict serialization
(140, (140+280)/2, (140+280+420+560)/4), not "overlap with contention".

**Why:** it is not a saturated GPU. A single 128K prefill at 933 tok/s is ~50 TFLOP/s aggregate for a 27B
model, about **19% of 4×T10 FP16 tensor-core peak**, and it is nowhere near the weight-bandwidth wall
either (chunk 4096 amortises weights to ~10.6 GB/s against ~1,320 GB/s of aggregate capability). The wall
is structural: the scheduler runs one prefill at a time on the whole TP group. `--concurrent-prefill`
(which production runs) overlaps **prefill with decode lanes**, not prefill with prefill — do not describe
it as "concurrent prefill is already on".

**How to apply:** any prefill throughput proposal must say which wall it moves. Kernel scheduling (P2-1)
chases the 80% idle compute and is the hard road (QPN regressed three times). P2-5 (put two requests'
prefill chunks in one forward) converts the same idle compute into aggregate throughput with a ~2× ceiling
at C2 and more at C4, and it is the only structural step up for long-prompt traffic. Cheap sweeps are
already exhausted: prompt splits (`NINFER_PROMPT_SPLITS`) lose at 64K, 128K and 256K, and the loss grows
with length (`[[../docs/performance/tesla-t10-optimization-plan-2026-11-27.md]]` 变更 26).

Two harness gotchas this measurement needed, both fixed in `profiles/bench/t10-optimization/bench_v2.py`:
the `concurrency` suite **ignores fixtures** (it always sends the AIME decode fixture), so long-prompt
concurrency points must use the `context` suite, which honours the fixture and sizes its thread pool off
`concurrency`; and the `context` suite used to send N byte-identical prompts, which turns a serialization
measurement into a reuse measurement (a re-sent 164,901-token prompt hits 99% of its prefix and prefills
in 2.1 s). It now prepends a per-lane session marker when `concurrency > 1`.

**Related:** [[prefill-reuse-depth-dominates-ttft]], [[p1-1a-closed-prefill-mmq-local-optimum]],
[[prefill-cublas-needs-row-split]], [[c8-decode-is-gpu-bound-not-launch-bound]]
