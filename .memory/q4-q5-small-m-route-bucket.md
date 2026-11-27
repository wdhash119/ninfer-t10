---
name: q4-q5-small-m-route-bucket
description: On 4xT10 the q4/q5 row-split GEMM route table drops from a small-M kernel to a wide-row sliced kernel above 8 tokens, costing ~6x per launch; switching the <=16 bucket to the R16 tile recovers 40-43%, and the whole effect is invisible on GGUF-block artifacts
type: fact
---

`src/ops/linear/q{4,5}/*_general.cu::select()` picks by token count. Measured 2026-11-27 with
`compare_decode_profiles.py` on nsys profiles of the same artifact at 8 vs 10 verification rows per
round: at <= 8 tokens the projections run the small-M kernels (`q5_small_t_mma` ~68 us,
`q4_ksplit_mma` ~50 us per launch); at 9..16 tokens they fall to `*_a16_sliced_k_mma_kernel` at
255 us (q5) and 424 us (q4) per launch. Per decoded token that was +19.0 ms of the +19.4 ms
wall-clock difference — 98% of the DFlash2 "8 verification rows" cliff.

One line changed the outcome: `tokens <= 16` in `q4_general.cu` from `SlicedR32T16W4S2` to
`SlicedR16T16W4S2` (already instantiated in `q4_instances.cuh:74`; q5's own bucket already used the
R16 tile). Measured on `build-plan/` with two rounds each: DFlash2 10 rows 51.2 -> 72.9 per stream
(+42%), 12 rows 47.4 -> 67.2 aggregate, 16 rows 49.6 -> 69.5; row-split MTP3 at C4 (16 rows)
77.7 -> 111.1, which removes the "row-split scales negatively with concurrency" observation.
Controls at 8 rows and 4 rows moved by 0-1%.

**Two things that are easy to get wrong**: (1) the change is **inert on the production artifact** —
GGUF-block weights decode through `mul_mat_q<ggml_type>`, and `nsys decode-mtp3.sqlite` contains zero
`a16_sliced` / `ksplit` / `rowsplit` launches, so it neither helps nor risks the live instance;
(2) `q5_small_t_mma.cuh:156` has `static_assert(XCols == 4 || 8 || 16 || 32)` — **XCols 16 and 32 are
legal instantiations that the route table never uses**, so the q5 side of the same fix is available
without touching the kernel.

**Why**: without the kernel-level attribution this looked like a hardware/speculative-decoding limit;
it is a schedule choice, and the fix is one line in a table.

**How to apply**: when a decode-shaped GEMM (rows = lanes x (drafts+1)) crosses 8 rows and performance
falls off, check `select()` first and price alternatives with the same nsys diff. Before claiming any
of this on production, confirm the artifact's kernel family. Also note `run_night.py --output <relative>`
resolves against REPO, not the current directory.

**Related**: [[dflash2-verify-row-cap]], [[tp-exchange-protocol-floor]],
[the night measurements sections 8-10](../docs/performance/tesla-t10-p0-night-2026-11-27.md)
