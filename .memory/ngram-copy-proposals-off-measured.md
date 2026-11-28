---
name: ngram-copy-proposals-off-measured
description: Ngram copy proposals (--ngram-draft-tokens 15) were measured on production-shaped agentic traffic on 4xT10 and are a net loss - 7.2% of output tokens are copies but they sit in only 2.3% of rounds, while decode rounds/s falls 6%, neural acceptance falls 4.4 points, and the copy index takes 22% of KV capacity - so production keeps the flag at 0
type: decision
---

Measured 2026-11-29 with `bench/agentic_ab` (130 requests per arm, same binary, same launch line,
the only difference `AB_TREATMENT_EXTRA_FLAGS="--ngram-draft-tokens 15"`; 99.1 min for both arms).
Copy proposals had never been tested on this box: production pins `--ngram-draft-tokens 0`, and every
P0 night point inherited that constant, so the "no juice left in the parameters" conclusion never
covered it. The engine's own default with `--spec` set is 15.

| metric | control (ngram 0) | ngram 15 |
|---|---|---|
| output tok/s, one request decoding | **70 (66-73)** | 65 (60-71) |
| decode rounds/s, one request | 25.1 | 23.6 (-6.2%) |
| tokens per round, one request | 2.77 (2.61-2.94) | 2.75 (2.53-3.03) |
| neural acceptance | 54.8% | **50.4%** |
| average / p90 TTFT | 10.8 / 15.3 s | 14.5 / **42.5** s |
| prompt tokens served from cache | 86.9% | 83.5% |
| prompt tokens actually prefilled | 801,518 | **1,035,670 (+29%)** |
| KV capacity the engine reports at startup | 701,952 tokens | **546,112 tokens (-22%)** |
| workload wall time | 42.2 min | 55.4 min (+31%) |

The mechanism itself is strong - on a fixture built to be pure copy
(`examples/cli/messages/copy_edit_8k.json`, made by `tools/bench/make_copy_fixture.py`) width 15 takes
tokens/round 3.23 -> **14.19** and cuts a 512-token decode from 10.29 s to 3.71 s (2.77x at C8,
2.85x at C1). What kills it in production is the mix: the replay accepted 12,822 copied tokens =
**7.24% of output**, but inside only **1,538 of 66,819 rounds (2.3%)**.

**Why**: three costs stack against a 2.3% hit rate. (1) Width - at C>1 a lane verifies at most 16
columns (GDN conv-record workspace), so 8x4 becomes 8x16 columns/round: -6% rounds/s at 1-2 lanes,
-13% aggregate on a novel-text fixture at C8. (2) **Displacement** - a copied token that wins a verify
position is no longer a neural accepted token, so neural acceptance fell 54.8% -> 50.4% and
tokens/round did not move at all; a drafter A/B that reports only total acceptance cannot see this.
(3) **Memory** - the copy index is reserved at startup and cost 156K tokens of KV capacity (-22%),
so less prefix cache survives, main-session turns re-prefilled the whole prompt 4 times instead of 1,
prefill rose 29% and p90 TTFT went 2.8x. Narrower widths do not rescue it: yield and width cost both
scale with the flag, so the 2.3%-of-rounds ratio is unchanged.

**How to apply**: keep `--ngram-draft-tokens 0` in production, and say it is measured, not inherited.
If a future engine release moves the copy index off the device or into the KV budget, the decode-side
result (-6% rounds/s for +0 tokens/round) still stands on its own, so re-measuring needs a reason.
For any drafter change, `profiles/bench/t10-plan-20261127/arm_stats.py` prints output tokens, thinking
share, rounds, tokens/round, neural acceptance and the ngram accepted breakdown from an arm's request
log - use it together with the `capacity` line in `serve.log`, which is where the memory cost shows up.

Related: [[t10-decode-c8-bandwidth-saturation]], [[agentic-ab-runner-t10-adaptation]],
[[dflash2-verify-row-cap]], [[production-t10-instance-launch]]
