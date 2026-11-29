---
name: prefill-reuse-depth-dominates-ttft
description: On production traffic TTFT is set by prefix-reuse depth, not kernel speed — the same 164,901-token prompt costs 2.1 s of prefill at 10 anchors and 188 s at 1; queue wait is irrelevant (p90 0.1 s)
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

**How to apply:** before touching prefill kernels (`p1-1a-closed-prefill-mmq-local-optimum`,
`prefill-cublas-needs-row-split` both say the kernel routes are at a local optimum), read the reuse-path
breakdown out of the request log; that is free and it prices the whole direction. When investigating why
`private_long_anchor` reuses shallowly, remember the knobs I first reached for are unavailable: Hybrid
(the alt prefix cache production runs) throws on `--auto-long-anchors`, `--long-anchor-spacing` and
`--max-long-anchors-per-continuation` (`model_instance.cpp:355-369`,
`hybrid-prefix-cache-spec.md` 1393-1394) — those are Legacy checkpoint-catalog options. The live surface
is Hybrid's own: `hybrid.device_snapshot_slots` (default concurrency + 2), `max_new_taps`, the Host tier,
tap publication (spec §7.4) and snapshot residency (§9.3). The 16,384 quantization is not the 64-token
tree block size: it comes from client cache markers (`translate.cpp:418` maps a request marker to
`PrivateLongAnchor`) or from the snapshot ladder.

**Not proven:** whether shallow anchors mean evicted snapshots, a ladder that stops at 16K, or a client
that only marks there. 99% and 10% alternate for the same prompt (99% then back to 10%), which points at
retention rather than per-round accumulation, but n=11 with no residency counters — measure before
building.

**Related:** [[p1-1a-closed-prefill-mmq-local-optimum]], [[prefill-cublas-needs-row-split]],
[[production-t10-instance-launch]], [[decode-round-cost-artifact-gap]]
