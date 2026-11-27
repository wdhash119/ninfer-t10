---
name: prefill-cublas-needs-row-split
description: The A8 / cuBLAS-INT8 prefill families only accept row-split weights, so --prefill-cublas is inert on GGUF-blocks artifacts like the production q4lynn one
type: project-fact
---

Every integer prefill route requires `is_row_split(weight.layout) && weight.group == 64` with
`qtype ∈ {Q4_G64_FP16, Q5_G64_FP16(+qhigh)}`:
`src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu:432`,
`src/ops/linear_swiglu/q4a8/a8_linear_add.cu:85`,
`src/ops/attn_input_proj/q4_q5/q4_q5_attn_input_a8.cu:76,79`,
`src/ops/wrapper/gdn_input_proj.cpp:277`.

Artifact layouts on this box (read straight from the artifact JSON header):
`qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer` (production) keeps its big linears in
`gguf_blocks_v1` (only ~0.24 GB is row-split) → the flag is set in the launcher but does almost
nothing; prefill runs on vendored `mul_mat_q` (64% of the Nsight kernel mix).
`qwen3.8-27b-ult-unc-q4_k_m-v3.ninfer` is entirely `row_split_k128_v1` → eligible.

**Why**: an A/B against a GGUF artifact measures `mul_mat_q`, not the 118 TF/s INT8 tensor-core path,
so "cuBLAS prefill is only worth 10%" conclusions drawn from q4lynn are wrong. The same layout rule
also gates the rank-share fix: `--tensor-split` accepts arbitrary positive relative weights
(`src/product/tensor_split_options.h:18`), but uneven split fails CUDA graph capture on GGUF
128-row shapes — a constraint the production launcher comment records itself.

**How to apply**: before any prefill A/B, read the artifact header's `layout` per object and say in
the report which route is actually engaged. Rank-share (uneven `--tensor-split`) experiments belong
on row-split artifacts only. To give q4lynn the integer path without changing the model, repack the
same source with `--recipe qwen3_8_27b` (row-split q4/q5/q8), accepting the documented per-row weight
scale trade (`w4_cublas_prefill.h:23-42`: ppl +0.072% MLP+out_proj, +0.156% including attn/GDN inputs).

**Related**: [[production-t10-instance-launch]],
[the plan](../docs/performance/tesla-t10-optimization-plan-2026-11-27.md) and
[its survey](../docs/performance/tesla-t10-ceiling-survey-2026-11-27.md)

**补充 (2026-11-28 06:25)**: the reason is narrower than "row split". What is fast on SM75 is the
**int8** path (`cutlass_75_tensorop_i8816gemm_s8_128x128_tn`, and cuBLASLt's 8I/32I TN GEMMs).
Feeding the same shapes to cuBLAS with **bf16** operands is a 3.5x GPU-time *regression*: on sm_75
`cublasGemmEx(CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F)` resolves to
`magma_sgemmEx_kernel<float, __nv_bfloat16, float>`, which is not a tensor-core kernel
(nsys decode-gguf-dq.sqlite vs decode-gguf-prefill.sqlite). The 68-73 TF/s figure quoted in
docs/performance/tesla-t10-ceiling-survey-2026-11-27.md is **fp16**, not bf16 — do not transfer it to
bf16 on this architecture. Related: [[sm75-cublas-bf16-no-tensor-cores]]
