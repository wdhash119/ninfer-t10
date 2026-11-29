---
name: decode-round-cost-artifact-gap
description: On 4xT10 the aggregate-throughput gap between quantization artifacts is fixed cost per decode round (GGUF 10.0 ms vs row-split 23.2 ms at 16 verification rows), not GPU work per round; measure it with round_cadence.py, not tok/s
type: fact
---

Every throughput point already logs `spec_rounds`, `spec_drafted_tokens`, `spec_accepted_tokens` and
the steady rate, so `profiles/bench/t10-plan-20261127/round_cadence.py` can rebuild the round cadence
from the matrices with zero GPU time. Measured 2026-11-28 with one binary, one spec, one fixture, and
only the artifact/lane count changing:

| artifact | 8 rows | 16 rows | 24 | 32 |
|---|---:|---:|---:|---:|
| GGUF blocks / MTP3 (production) | 16.4 | **10.0** | 8.6 | **7.7** |
| row-split / MTP3 after the q4 route fix | 22.5 | 23.2 | | |
| row-split / MTP3 before the fix | 22.5 | 34.1 | | |
| nvfp4 / MTP3 | 47.9 | | | |

`tokens/round` is ~2.9 on **every** artifact (acceptance 60-66%), so aggregate differences are exactly
rounds/s differences: at 16 rows GGUF takes 10.1 ms per round and row-split 23.2 ms, and 23.2/10.1 =
the whole 246 vs 111 aggregate gap. Meanwhile the nsys per-round GPU work differs by only 7%
(261 vs 245 ms summed over four cards), so most of row-split's fixed cost sits outside that accounting
(dependent launch chain, two extra `dequantise_row_to_int8` launches per projection, engine-reported
`decode_host` ~8.4 ms/round).

Two structural consequences: GGUF's round gets *cheaper* as lanes are added (16.4 -> 10.0 -> 7.7 ms)
because its fixed cost (weights + exchange) amortizes and it is close to the bandwidth floor, which is
why C2 -> C8 buys 2.42x; row-split's round does not get cheaper (22.5 -> 23.2 ms), so it cannot scale
with lanes at all. Closing that gap needs a 2.2x cut in fixed round cost.

The same accounting later bounded what "cut fixed cost" is worth. Widening the GGUF round from 8x4 to
8x16 verify columns (ngram copy proposals, `--ngram-draft-tokens 15`) costs only **+21%** ms/round on
novel text and +59% on a copy-heavy round, measured at C8 (`matrix-w`, 2026-11-29): rows are not where
the round spends its time, so a drafter that needs more columns is nearly free, and a drafter that does
not get more accepted tokens out of them buys nothing. Weight bytes and verify columns are both
discounted ~3x against their naive bandwidth price; see [[t10-decode-c8-bandwidth-saturation]] and
[[ngram-copy-proposals-off-measured]].

**Why**: tok/s alone conflates cadence and acceptance, which is how "artifact X is slower" got argued
for hours without locating the cost. Rounds/s and tokens/round separate the two mechanisms.

The GPU side of that fixed cost is now measured, on the route production runs (C8, MTP3, q4lynn,
graph-launched; fresh nsys profile `nsys/decode-c8-graphs.nsys-rep`, decode slice, device 0, shares of
kernel time in the slice): gguf bridge weight path (`ops::gguf::detail::vec::kernel` + `jobs_kernel`,
`src/ops/linear/gguf/ggml_bridge_vec.cuh`) ~32%, `mul_mat_q` ~29%, TP exchange ~18% (of which
`tensor_parallel_peer_flags_kernel` 10.5% and `tensor_parallel_copies_kernel` 6.9%), gated-delta-net
~8%, activation `quantize_vector_kernel` 1.2%, rmsnorm ~0.9%. ~220 kernel launches per engine round;
the exchange is already batched (~19 flag launches + ~3 copy-set launches per round, each launch
carrying many ranges). Absolute per-round shares cannot be read from the trace (nsys inflates round
duration ~28x, 193 ms per round span), so the exchange's absolute cost comes from the standalone probe
instead: 0.89 ms/card/round, which matches the profile's 10.5% x 7.0 ms = 0.74 ms. Against the current
7.0 ms round that floor is **12.7%**, not the 3% the optimization plan recorded (3% was measured
against the old 25-30 ms row-split round) - see [[tp-exchange-protocol-floor]] and
[[c8-decode-is-gpu-bound-not-launch-bound]].

That floor has now been partly paid back and the payback bounds the rest: shipping a decode round's
partials as int8 (`--tensor-parallel-decode-partials int8`, which moves the 640 KiB FP32 payload to
152 KiB and switches the exchange from the scatter-flag route to peer-write-whole) takes the C8 round
from 7.7 ms to 6.9 ms at production's `NINFER_GGUF_MARLIN=0`, +14.7% aggregate. What the round still
pays for the exchange after that is 9.8% of decode GPU busy = 0.68 ms per 6.9 ms round, of which
0.44 ms is `copies_kernel` moving P2P bytes and ~0.1 ms is launch/protocol — 1.7 us per exchange at
131 exchange points per card per round (`exchange_share_within_rounds.py`, counted only inside the
engine's own round ranges). So the remaining axis is bytes only: fusion (producer epilogue push +
consumer prologue await) could take the ~0.1 ms, and block O had already shown by wall clock that
halving the protocol round trips does not move the round at all, so **3b is closed**. Block Y then
closed the other half of the sentence: the exchange payload went 640 KiB (FP32, 7.7 ms) -> 320 KiB
(BF16, 6.4 ms) -> 160 KiB (int8, 6.2-6.9 ms), i.e. **halving below 320 KiB buys 0.3%**, so int4 was
cancelled before it cost a format. The exchange line is now closed in four directions, each with a
wall-clock measurement behind it: protocol form (block O), launch/submission (block G), fusion
(3b), bytes (block Y). Read the route tables before crediting bytes: the whole-route threshold is
format-dependent (152 KiB for int8, 56 KiB for bf16), so a payload change usually moves the route
with it, and busy percentages from profiles have been wrong here three times now — always price with
`round_cadence.py` aggregate or a wall-clock A/B. Two calibrations
come with the measurement. The
exchange's *share* is a function of what the rest of the round costs: on AIME26 thinking runs, where a
request's own decode rounds cost tens of ms, the same saving moved per-stream decode only +2.6%.
And every absolute cadence number in this note exists in two versions — the harness environment does
not export `NINFER_GGUF_MARLIN=0` (production does, line 17 of its launch script), and the control
round is 7.0 ms with MARLIN on, 7.7 ms with it off. See [[int8-decode-partials-measured]].

**How to apply**: before comparing any decode change, quote `round_cadence.py` numbers (ms/round and
tokens/round). Remember the nsys decode slices are an eager warm-up sample (identical kernel counts
across profiles, `NVTX round spans exist only for eager rounds`) — kernel *composition* is comparable,
absolute ms per round is not. Related: [[q4-q5-small-m-route-bucket]],
[[tp-exchange-protocol-floor]], [[dflash2-verify-row-cap]]
