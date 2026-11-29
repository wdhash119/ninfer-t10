---
name: int8-decode-partials-measured
description: --tensor-parallel-decode-partials int8 buys +14.7% aggregate at C8 (7.7 -> 6.9
  ms/round, 2 rounds, production's MARLIN=0) and is accuracy-neutral on AIME26 (21/30 -> 22/30) at
  the cost of 1.8 points acceptance; it triples engine host cost per round, which is hidden at 8 lanes
type: decision
---

Lever ③a: a decode round's tensor-parallel partials can be shipped rounded
(`--tensor-parallel-decode-partials fp32|bf16|int8`), reusing the machinery prefill already uses for
`--tensor-parallel-prompt-partials`. At C8 the FP32 partials are 640 KiB per round, which is over the
whole-write threshold, so the exchange falls back to the scatter-flag route (143-253 us per round
startup log); int8 makes the same payload 152 KiB and selects the peer-write-whole route (30 us).

Measured twice, both 2 interleaved rounds, C8 / MTP3 / 8K prompt / 512 decode tokens, with
production's `NINFER_GGUF_MARLIN=0` exported (`matrix-p-m0`, `matrix2-p-m0`):

| arm | 聚合 tok/s | ms/round | 轮/s | tokens/round | accept | engine host ms/round |
|---|---:|---:|---:|---:|---:|---:|
| P0 FP32 (production today) | 320.5 / 322.2 | 7.7 / 7.7 | 129.4 | 2.87 | 62% | 1.07 |
| P1 int8 partials | 369.0 / 367.0 | 6.9 / 6.9 | 145.0 | 2.82 | 61% | 3.47 |

**+14.7% aggregate, +12% rounds/s, −10.4% ms/round**, repeatable to <1%. The engine's own host work
per round triples (1.07 -> 3.47 ms) and still does not reach the critical path, because 8 lanes queue
deep enough to hide submission — the same result as [[c8-decode-is-gpu-bound-not-launch-bound]], now
reproduced on a second lever.

Quality, on the route production runs (AIME26, 30 problems, `eval/run_t10_decode_partials_ab.sh`):

| arm | accuracy | per-stream decode tok/s | tokens/round | accept | TTFT med/p90 | tokens generated |
|---|---:|---:|---:|---:|---|---:|
| FP32 partials | **0.700** (21/30) | 39.31 | 2.88 | 62.6% | 0.50 / 1.64 s | 261,093 |
| int8 partials | **0.733** (22/30) | 40.34 | 2.82 | 60.8% | 0.49 / 1.61 s | 287,783 |

One problem apart at n=30, so no measurable accuracy cost; the acceptance drop (62.6 -> 60.8) is real
and is the mechanism by which a greedy trajectory can take a different branch. Per-stream decode gain
is only +2.6% there because thinking chains run 10-20x longer contexts than the cadence fixture, and
a fixed exchange saving is a smaller fraction of a round that already costs tens of ms. The int8 arm's
*worse* wall time (7,219 s vs 6,722 s summed over requests) is that it generated 10% more tokens, not
a throughput effect.

**Why**: this is the first lever in the decode line that pays more than it costs, and it is the only
one that did not need producer/consumer surgery: the exchange, the barrier and the prefill format were
all already there.

**How to apply**: `--tensor-parallel-decode-partials int8` requires `--tensor-parallel`, is a no-op
(and rejected) on own-family engines, and must round to the same format as
`--tensor-parallel-prompt-partials` — one exchange holds one rounded copy sized for one format, so
`prompt int8` + `decode bf16` is refused at startup (`check_tensor_parallel_partials_pair`). Production
is already int8 for prompts, so int8 decode is the only free choice today. Do not gate this lever with
`ninfer-perplexity`: its scoring passes are prefill-phase forwards, so it reports identical numbers for
both arms while measuring nothing. Gate it with a decode-heavy suite. Reproduce with
`NINFER_GGUF_MARLIN=0 bash` around the run — the harness environment does not carry it, and the whole
night's absolute cadence numbers shift with the kernel choice.

**Follow-up (block Y, 2026-11-29): the byte axis is exhausted, so do not build int4.** Measuring the
middle point needed a format change and did not: `rounded_bytes()` already sizes the exchange's rounded
copy for whichever of BF16 and Int8 is wider and each pass rounds at its own format, so the only thing
stopping a per-phase format was `check_tensor_parallel_partials_pair`; that check is gone (bands are
now calibrated for the wider of the two formats via `tensor_parallel_rounded_calibration`). Three points
on the payload axis at the cadence shape: 640 KiB/FP32 = 7.7 ms per round and 322 aggregate, 320 KiB/
BF16 = 6.4 ms and 369, 160 KiB/int8 = 6.2-6.9 ms and 368. **Halving below 320 KiB buys nothing** (0.3%,
inside noise), so int4 was cancelled before it cost a quantization format. Two things to keep from this:
the arms sit on different routes (int8's whole threshold is 152 KiB against a 160 KiB payload, so it
gets peer-write-whole at 30.0 us; bf16's whole threshold is 56 KiB against a 320 KiB payload, so it
shares FP32's slower scatter route) — bytes and route are entangled here and cannot be cleanly split;
and the prize is gone either way, since no sub-320 KiB configuration beats the 320 KiB one. Also
measured: this lever's own `ms/round` jittered 6.9 vs 6.2 across two rounds while its aggregate held
within 0.3% — at that resolution read the aggregate.

Status: **promoted to the production launch line 2026-11-29 02:37**. Rollback is one flag plus a
restart — `/public/llm/ninfer-qwen3.8-27b.sh.bak-20261129-pre-int8partials` is the previous line
(diff-verified: one switch). Verified after the restart by the running process's argv (both partials
switches int8, as the pair rule requires), by the engine's own startup calibration printing
`int8 partials: peer-write whole to 152 KiB (30.0 us)` — the route being bought — and by the fixed
NIAH needle at 8K, 64K (62 s) and 128K (129 s) all returning `ORCHID=493817; COLOR=COBALT`. The n=30
AIME evidence is still thin and GPQA was not run; if code-task regressions show up, roll the flag back
before looking for another cause.

**Related**: [[decode-round-cost-artifact-gap]], [[tp-exchange-protocol-floor]],
[[c8-decode-is-gpu-bound-not-launch-bound]], [[production-t10-instance-launch]],
[[monitor-start-runs-under-sh-dash]]
