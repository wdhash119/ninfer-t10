---
name: prefill-reuse-depth-dominates-ttft
description: Production TTFT is prefill work, not queueing (queue p90 0.1 s); read computed_prefill_tokens and prefix_reuse_path from request_done to price it — but reuse depth tracks the true shared prefix, so only re-sent prompts are cheap
type: project-fact
---

`request_done` events carry the two fields that turn cache behaviour into wall clock:
`result.computed_prefill_tokens` (tokens actually prefilled after reuse) and `timings_seconds.prefill`.
Grouping production's 471 requests with prompt >= 20K by `result.prefix_reuse_path` (window ending
2026-11-29 04:40): 33.23M prompt tokens, only 4.31M (13.0%) actually computed, 83.6 minutes of prefill
wall clock.

| reuse path | n | computed/prompt p50 | prefill s p50 | TTFT p50 |
|---|---:|---:|---:|---:|
| `private_endpoint` | 347 | 0.8% | 0.8 | 1.2 |
| `private_long_anchor` | 39 | 37.7% | 17.6 | 17.6 |
| `private_response_replay` | 21 | 2.3% | 1.3 | 1.3 |
| `shared_stable_prefix` | 19 | 56.1% | 54.0 | 60.1 |
| `root` (genuine first touch) | 18 | 100% | 34.2 | 42.6 |

Within one length family (prompt 164,901, seen 11 times) hits quantize to multiples of 16,384: 10
anchors -> 1,061 tokens computed, 2.1 s prefill, 8.9 s TTFT; 2 anchors -> 132,133 tokens, 188.3 s,
200.3 s; 1 anchor -> 148,517 tokens, 187.1 s, 205.9 s. **A 90x spread on the same prompt.**

**Why:** prefill on this box runs ~1,000 tok/s aggregate, so 130K recomputed tokens *is* two minutes of
TTFT. Reuse depth, not kernel speed, is what those users feel. `engine_timing.queue_wait_seconds` is
p50 0.015 s / p90 0.1 s / p99 8.0 s / max 39.7 s (n=711), so there is no queueing term to blame — TTFT
is the prefill work itself. Cutting duplicated prefill cuts TTFT directly.

**Correction (same session, measured right after): the causal reading above is wrong; the measurement
method is right.**
The 12 requests with prompt 164,901 are `message_count = 1, tool_count = 0, has_tool_history = false` — a
long-context *eval* sending one giant message, not agent conversations. Three findings follow, each
killing a candidate lever:

1. `materialization.best_reuse_prompt_tokens` equals `prefix_cache_hit_tokens` on every one of them, so the
   engine found the real shared prefix: hits of 16,384 / 32,768 / 163,840 are the haystack's block
   boundaries (needle in block 1 / 2 / 10). The cache did not fail; `max_long_anchors_per_continuation = 2`
   is not the binding constraint and the anchor knobs are not the lever.
2. They run **serialized** (the next arrives ~200 s after the previous completes), so cross-request prefill
   batching (P2-5) and duplicate coalescing have nothing to work on — the three 99% hits were re-sends of
   the prompt that had just finished, and the cache already caught them.
3. What is left is the honest wall: 148,517 tokens in 190 s = **780 tok/s of long-prompt prefill**.

So keep the method (the three log fields price any TTFT direction for free, and the queue-wait numbers
stand) and drop the "reuse depth is being starved" conclusion. The untested variable is the one block Q
never covered at this length: `NINFER_PROMPT_SPLITS` was only swept at 64K/128K, where it got monotonically
worse, while the attention share of a prefill grows quadratically (19% at 64K, ~37% at 164K by the
attention×6.6 / GEMM×2.6 scaling) — see block Z.

**How to apply:** before touching prefill kernels (`p1-1a-closed-prefill-mmq-local-optimum`,
`prefill-cublas-needs-row-split` both say the kernel routes are at a local optimum), read the reuse-path
breakdown out of the request log; that is free and it prices the whole direction.

The config that explains it is in the log itself — the `server_start` event echoes
`engine.context_cache`, and for this deployment it reads: `mode = legacy`,
`automatic_long_anchors = false`, `max_long_anchors_per_continuation = 2`, `branch_anchors = false`,
`endpoint_anchors = true`, `progress_anchor_tokens = 16384`, `long_anchor_min_spacing_tokens = 1024`,
`max_private_continuations = 16`, `max_shared_prefixes = 8`. So the 16,384 quantization is
`progress_anchor_tokens` (long prefills drop a progress anchor every 16,384 tokens), and the thing capping
reuse depth is `max_long_anchors_per_continuation = 2` — a 165K-token conversation keeps two long anchors,
so a divergence below them re-prefills 130K+. The candidate levers are one flag each:
`--max-long-anchors-per-continuation 8..12`, `--branch-anchors`, `--progress-anchor-tokens 4096`. Their
cost is KV residency (each retained anchor pins the pages on its path), the same trade that made the ngram
experiment lose 22% of KV capacity — so measure C8 cadence and KV capacity next to reuse.

**Read the live `server_start` echo, not the docs, for cache mode.** I first concluded from
`hybrid-prefix-cache-spec.md` (which says the hybrid cache is "the default" and rejects the legacy anchor
options) that this box ran Hybrid and the anchor knobs were unavailable. That was wrong — the deployment
is Legacy; "the default" there describes a CLI switch, not this instance. The Hybrid knobs
(`--cache-tap-ladder`, `--cache-taps-per-request`) are irrelevant here.

**Not proven:** whether shallow anchors mean evicted snapshots, a ladder that stops at 16K, or a client
that only marks there. 99% and 10% alternate for the same prompt (99% then back to 10%), which points at
retention rather than per-round accumulation, but n=11 with no residency counters — measure before
building.

**Related:** [[p1-1a-closed-prefill-mmq-local-optimum]], [[prefill-cublas-needs-row-split]],
[[production-t10-instance-launch]], [[decode-round-cost-artifact-gap]]
