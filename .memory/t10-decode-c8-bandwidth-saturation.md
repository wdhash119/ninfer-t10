---
name: t10-decode-c8-bandwidth-saturation
description: Production Qwen3.8-27B decode on 4xT10 at --max-concurrency 8 runs 129.4 rounds/s which equals ~374 GB/s of weight traffic — the measured DRAM ceiling — so no decode kernel work is left; only bytes-per-round and acceptance remain
type: fact
---

Measured 2026-11-28 on the live configuration (q4lynn GGUF-block artifact, MTP3, `--max-concurrency 8`,
8K prompts, two rounds): aggregate 322.1/322.0 tok/s, 7.7 ms per round, 129.4 rounds/s, 2.87 tokens per
round, acceptance 62%.

At 129.4 rounds/s the per-card bytes streamed per round implied by the DRAM line (375 GB/s, measured by
`profiles/probe-20261127/`) is **2.90 GB**, i.e. 11.6 GB per round across four cards against 19.19 GB
resident on them (`device 0 weights 5.78 GiB` + `4.47 GiB x 3`): roughly 60% of resident weights moves
each round (host-resident embeddings, unused vision tower, per-layer read patterns). The comparison that
matters is the single-stream case: C1 runs 45.9 rounds/s = 133 GB/s per card (35% of peak), and the lane
ladder C2/C4/C6/C8 = 134/246/281/322 aggregate walks that utilization to ~100%.

**Why**: it says which levers are still real. Decode work is not one of them at C8 — the round is the
weight-read. What can still move aggregate: (a) fewer bytes per round (harder quantization, gated by
GPQA + fixed NIAH + ppl), (b) more accepted tokens per round (drafter quality; 2.87 -> 3.3 is +15% at
unchanged cadence), and (c) prefill, which is nowhere near its line (single-stream 1,221 tok/s against an
8,560 tok/s INT8 roofline = 14%).

**How to apply**: before starting any decode kernel project on this box, compute rounds/s x bytes-per-round
per card and compare against 375 GB/s. Sweeps already closed at C8: `--draft-tokens` d2 316-319,
**d3 322**, d4 300-309, d5 297; dropping `--adaptive-mtp` 323 (no change); peer-read transport 315
(-2%). Related: [[decode-round-cost-artifact-gap]], [[tp-exchange-protocol-floor]],
[[production-t10-instance-launch]]
