---
name: t10-q6k-to-q4k-requant-route
description: Decode lever tier 1 (q6_K -> q4_K) was built this way, passed the byte and quality plumbing, and still did not pay - 8.5% fewer bytes bought only +3.0% rounds/s while acceptance fell 2.8 points and ppl +0.66%, so route B's quality parity was real but irrelevant at this operating point
type: decision
---

Measured 2026-11-29 with `profiles/bench/t10-plan-20261127/validate_q4k.py` (paired through
`tools/artifact/bindings.py`, numbers referred to the BF16 base by removing the 0.063 / 0.048
FP8-export floor of [[artifact-manifest-name-pairing]]):

| what | relative L1 vs base |
|---|---|
| q6_K as shipped in the artifact | 0.0071 |
| fresh q4_K by llama.cpp (the artifact's own q4_K tensors) | 0.0802 (down) 0.0753 (gate) |
| fresh q4_K by `quantize_q4_k` in this repo | 0.0829 / 0.0828 |
| **q4_K built from the artifact's own dequantized q6_K values** | **0.0827 (down) 0.0845 (gate)** |

Two conclusions that were not obvious:

1. **Requantizing from q6_K is not a meaningful quality penalty.** The q4 step relative to signal
   is grid-independent (0.0827 on the q6 grid vs 0.0829 on the FP8 grid), and q6_K's own error
   (0.0071) adds in quadrature, so route B's total is ~3% above a fresh llama.cpp q4_K. Reading
   the raw columns of that table in the wrong reference frame says the opposite: `q4(of q6) vs FP8
   source` = 0.1026 looks 24% worse than `fresh q4 vs FP8 source` = 0.0830, but the first includes
   the BF16->FP8 term and the second does not.
2. **This repo's writer is 3.5-6% behind llama.cpp's `make_qkx2_quants`** (0.0829 vs 0.0802 on the
   same shape), and re-quantizing an already-q4_K tensor with it moves the codes by 0.026-0.027
   relative L1 - a layout error would land near 1.4, so that number is the writer's search gap and
   nothing else. It is a knob to keep, not a blocker: 0.003 of extra noise against a 0.073 q6->q4
   jump is not what will decide ppl.

Route A (`/public/src/llama.cpp` producing a new GGUF, then importing via the
`qwen3_8_27b_gguf` recipe) is **not available as the cheap version** here: the source GGUF
(`/opt/coder390/Q4LynnStyle/Qwen3.8-27B-Coder390-Q4LynnStyle-MTP.gguf`) is not on this box, so A
means HF -> GGUF from the FP8 export and re-quantizing all 27B with a new type map - which
re-bases every tensor, so a ppl delta would no longer be attributable to the q6_K -> q4_K lever,
and it re-derives structure the recipe currently inherits (MTP `blk.64.nextn`, the qkvz / gate_up
groupings, the A8 activation policies).

Byte bill from the manifest itself (each object counted once, packed gate/up and qkvz attributed
to one name): `q6_k` = 6.042 GiB total, of which `down` 1.770 + `gate_up` 1.738 + `qkvz` 0.385 +
`attention/output` 1.178 are card-resident and `output_head` 0.971 is host-resident. Dropping only
the card-resident q6_K to q4_K (4.5 bpw) saves **1.595 GiB = 8.9%** of the 18.04 GiB text tower;
converting the head too would be 1.90 GiB = 9.5% but the head is not on the GPU DRAM path.
At the time this was written the C8 round was believed to sit at the DRAM wall (374 of 375 GB/s)
with bytes converting ~1:1 into rounds/s; the measured coefficient turned out to be ~1/3
([[t10-decode-c8-bandwidth-saturation]]), which is what killed the lever, not the quantization.

**Why**: the two routes look close on quality and far apart on blast radius. A re-bases a whole
artifact that has a hard-won concurrency property (GGUF-block C2->C4 scaling 1.84x, see
[[t10-decode-c8-bandwidth-saturation]]); B touches 5.07 GiB of objects and leaves every other byte
identical, so any ppl/NIAH/GPQA movement is the lever and nothing else. That is why B was built
first, and it is why the measurement below is trustworthy.

**How to apply**: build tier 1 as an artifact rewrite (read the q6_K objects through
`tools/artifact/bindings.py`, `dequantize_q6_k` -> `quantize_q4_k`, re-emit with the same writer
and everything else byte-copied), then gate it on `round_cadence.py` ms/round + tokens/round before
ppl -> NIAH -> GPQA. If ppl comes back worse than the ~0.08 noise budget suggests, the first knob
is llama.cpp's super-block search in `quantize_q4_k`, not a different route. Tier 2 (`q5_k -> q4_k`,
+3%) and tier 3 (`q8_0 -> q6_k`, +3%) reuse the same rewrite; note that
`quantize_q5_k`/`quantize_q6_k` writers do not exist yet - only readers.

### What the gate actually said (measured 2026-11-29, block U, three interleaved rounds)

The route worked exactly as predicted on the physics and still failed the gate:

* `tools/convert/requant_blocks.py` converted 102 objects, 18.743 -> 17.149 GiB (**-1.594 GiB,
  8.50%**) in 207 s, everything else byte-identical; the engine loaded it and per-card peak memory
  fell 7729 -> 7317 MiB (= 1.594 GiB / 4, so the shrink is really resident).
* **Round cadence**: tokens/round 2.870 -> 2.788 (-2.86%, deterministic - the three rounds gave
  1423 rounds / 2661 accepted vs 1465 / 2619 every time), acceptance 62.5% -> 59.7%; rounds/s
  138.0 -> 142.1 (**+3.0%**) with a round-to-round spread of ±8% in *both* arms (control ms/round
  7.0 / 7.7 / 7.0); aggregate 321.6 -> 322.8 = **+0.4%**, third round -2.4%.
* **ppl** (`ninfer-ppl-1m-v1 --quick`, 261,167 tokens): 4.2214 -> 4.2490 = **+0.656%**, all four
  domains worse - 9x the +0.072% A8 precedent that the plan uses as its yardstick.
* The one real win is on the other axis: prefill 935.8 -> 968.2 (**+3.5%**, three rounds within
  0.2%) and worst-batch TTFT 1.838 -> 1.775 (-3.4%).

So the quantization quality argument (route B within 3% of a fresh llama.cpp `q4_K`) held, and the
byte-to-throughput conversion did not: see [[t10-decode-c8-bandwidth-saturation]] for the measured
1/3 coefficient. Verdict: **not promoted**; artifact
`qwen3.8-27b-coder390-q4lynnstyle-q8mtp-q4ktier1.ninfer` and the writer stay for a prefill-KPI
re-pricing or as the machinery for tiers 2-3 (whose expected payoff at 1/3 coefficient is +1.2% and
+1.0% rounds/s - not worth the same class of quality bill). NIAH/GPQA were deliberately skipped:
ppl + decode already disqualified promotion.

Related: [[artifact-manifest-name-pairing]], [[t10-decode-c8-bandwidth-saturation]],
[[decode-round-cost-artifact-gap]]
