---
name: p1-1a-closed-prefill-mmq-local-optimum
description: P1-1A (route prefill-sized ggml-block products through cuBLAS) was attempted three times on the T10 box and closed as null-or-negative; ggml's INT8 MMQ is the local optimum for prefill on this artifact
type: decision
---

Three attempts, all measured, all null or negative, each one caught only by the kernel mix:

1. Route gguf products ≥512 tokens to `gguf::dequantized_product` (BF16 scratch + cuBLAS):
   prefill flat, GPU time **3.5x worse** — on SM75 cuBLAS has no tensor-core path for bf16.
2. `materialise_gguf_q8_0_row` + the `is_gguf` hook in `linear_add`: +0.1/−0.1/−0.1% and
   **zero launches** of the new kernel.
3. Plus the `GGUF_Q8_0` promotion in `parameters.cpp` (the capture script had been passing
   `--prefill-cublas` the whole time): −3.4/+0.3/−0.0%, still **zero launches**, `mul_mat_q`
   at exactly the control's 33,340.

All four suspects were cleared: artifact layout/qtype strings, the family table's k values
(4352/1536 are listed), the calibrated bands (`[[511,"on"],[1500,""]]`, nothing `off`), and the
launch body (it consumes only the scratch the materialiser produces).

**Why**: the payoff ceiling had already collapsed from +22% (row-split artifact, measured) to
"the q8_0 subset, ~9%", and three consecutive nulls say the remaining dispatch puzzle is not
worth another round against that ceiling. Prefill was never the binding constraint — the
concurrency gap (4-9x) and the C8 bandwidth wall (374/375 GB/s) are.

**How to apply**: don't re-open this without first instrumenting the hook with a hit counter —
`integer_route_pair()`'s `PartProjectionWeights` arm (parameters.cpp:75-82) has **no format
filter**, so if down/out arrive as parts they were promoted before any of these patches, which
puts the blocker below the policy layer, or means these two families never reach `linear_add`.
Never describe `--prefill-cublas` as inert without saying which of the three configurations was
tested. The three commits stay on the branch (inert on production) as the reproducible evidence.
Related: [[sm75-cublas-bf16-no-tensor-cores]], [[prefill-cublas-needs-row-split]],
[[t10-decode-c8-bandwidth-saturation]]
