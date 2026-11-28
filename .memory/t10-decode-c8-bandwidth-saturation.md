---
name: t10-decode-c8-bandwidth-saturation
description: Production Qwen3.8-27B decode on 4xT10 at --max-concurrency 8 runs 129.4 rounds/s, which numerically equals ~374 of the measured 375 GB/s DRAM ceiling - but cutting 8.5% of the card-resident weight bytes only bought +3.0% rounds/s, so the round is ~1/3 weight bandwidth, not 100%; acceptance and per-round fixed cost remain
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

**Why**: it says which levers are still real. Decode work is not one of them at C8 — the round is mostly
a weight-read. What can still move aggregate: (a) fewer bytes per round (harder quantization, gated by
GPQA + fixed NIAH + ppl), (b) more accepted tokens per round (drafter quality; 2.87 -> 3.3 is +15% at
unchanged cadence), and (c) prefill, which is nowhere near its line (single-stream 1,221 tok/s against an
8,560 tok/s INT8 roofline = 14%).

### The byte lever was run, and it falsified the 1:1 reading (measured 2026-11-29)

`qwen3.8-27b-coder390-q4lynnstyle-q8mtp-q4ktier1.ninfer` is the production artifact with 102 q6_K
projection objects rewritten to q4_K: **-1.594 GiB (8.50%)**, everything else byte-identical, and the
engine's own per-card peak memory fell 7729 -> 7317 MiB (= 1.594 GiB / 4), so the bytes really left the
cards. Three interleaved C8/8K/MTP3 rounds against the production artifact:

* rounds/s 138.0 -> **142.1 (+3.0%)** where pure-bandwidth arithmetic predicts **+9.3%**;
* prefill, which does read every byte, moved **+3.5%** for the same -8.5% of bytes;
* tokens/round 2.870 -> 2.788 (-2.86%, deterministic), acceptance 62.5% -> 59.7%, aggregate **+0.4%**;
* ppl +0.656% (`ninfer-ppl-1m-v1 --quick`).

So the byte -> rounds/s coefficient at this operating point is **~1/3**, and 374-of-375 GB/s was an
accounting coincidence: roughly two thirds of the round is cost that does not scale with weight bytes
(launch chain, TP exchange, host work — see [[decode-round-cost-artifact-gap]] and
[[tp-exchange-protocol-floor]]). Corollary: tier 2 (`q5_K -> q4_K`, -1.03 GiB) is worth ~+1.2% rounds/s
and tier 3 (`q8_0 -> q6_k`) ~+1.0%, which is why the quantization line stops at tier 1
([[t10-q6k-to-q4k-requant-route]]).

A method point that fell out of the same run: **single-round cadence A/B on this box is worthless**. The
control's own ms/round went 7.0 / 7.7 / 7.0 across three rounds (±8%) — bigger than the effect being
measured. Trust only the deterministic counters (`spec_rounds` / `spec_drafted_tokens` /
`spec_accepted_tokens`, which repeated exactly) for quality-side deltas, and require >=3 interleaved
rounds before quoting any rate delta.

The follow-up experiment closed the other half of the same assumption. Widening the verify row is also
*cheap*: ngram copy proposals take C8 from 8×4 to 8×16 columns/round (4x) and cost only **+21%** round
time on novel text (measured on the AIME fixture; +59% on a pure-copy round). So "the round is at the
bandwidth wall" cannot explain row-count effects either — what the round is short of is **accepted
tokens**, not capacity, and buying them from context copies measured net negative
([[ngram-copy-proposals-off-measured]]): 7.2% of production output tokens are copies but they land in
2.3% of rounds, while the copy index cost 22% of KV capacity and TTFT +34%.

**How to apply**: before starting any decode kernel project on this box, compute rounds/s x bytes-per-round
per card and compare against 375 GB/s, then discount the answer by 3x — that is what the byte experiment
calibrated. Sweeps already closed at C8: `--draft-tokens` d2 316-319,
**d3 322**, d4 300-309, d5 297; dropping `--adaptive-mtp` 323 (no change); peer-read transport 315
(-2%); q4_K tier-1 bytes 322.8 (+0.4%, see above); `--ngram-draft-tokens 15` 277 (-14% at C8, net
negative on the agentic replay). Related: [[decode-round-cost-artifact-gap]],
[[tp-exchange-protocol-floor]], [[t10-q6k-to-q4k-requant-route]],
[[ngram-copy-proposals-off-measured]], [[production-t10-instance-launch]]
