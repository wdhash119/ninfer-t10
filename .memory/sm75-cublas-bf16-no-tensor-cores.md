---
name: sm75-cublas-bf16-no-tensor-cores
description: On SM75 cuBLAS GEMM with bf16 operands does not use tensor cores — cublasGemmEx(16BF,16BF,32F) resolves to magma_sgemmEx_kernel and costs 3.5x more GPU time than the kernel it replaces; only int8 (8I/32I TN) and fp16 are fast
type: fact
---

Measured 2026-11-28 by routing prefill-sized ggml-block products in
`src/ops/linear/gguf/gguf_linear.cpp` to the repo's existing dequantize-and-GEMM path
(`gguf::dequantized_product`, which dequantizes rows to BF16 scratch and calls cuBLAS). Throughput at
8K/64K/128K was flat (+0/−0/−0 against the same binary one commit back), while total GPU kernel time
grew **3.5x**: `mul_mat_q` fell from 33,340 launches to 3,334 but was replaced by
**`magma_sgemmEx_kernel<float, __nv_bfloat16, float>` at 61,218 launches, 83.7% of the capture**.
Profiles: `profiles/bench/t10-plan-20261127/nsys/decode-gguf-dq.sqlite` vs `decode-gguf-prefill.sqlite`.

Two secondary effects worth remembering: the dequant path splits by scratch capacity (16 MiB), so one
logical GEMM became 18 launches, and each pass re-runs the dequant kernel (61,295 launches).

**Why**: the tensor-core paths available on this architecture through cuBLAS are **int8** (`8I` in /
`32I` compute, which is what `w4_cublas_prefill.cu` uses and what the row-split artifact runs through
`cutlass_75_tensorop_i8816gemm_s8_128x128_tn`) and **fp16** (68-73 TF/s measured). bf16 falls back to a
legacy SIMT kernel. Any transfer of a "cuBLAS is faster" argument must say which operand dtype it means.

**How to apply**: on SM75, when a weight route needs a library GEMM, materialize to int8 or fp16; never
bf16. Before believing any prefill speedup number, diff the kernel mix — wall time alone hid this
regression completely. Also: a route change must update the workspace sizing function
(`gguf_project_workspace_bytes`), which has to stay a superset of what `gguf_project` allocates.

**Related**: [[prefill-cublas-needs-row-split]], [[decode-round-cost-artifact-gap]],
[the night measurements section 16](../docs/performance/tesla-t10-p0-night-2026-11-27.md)
