---
name: qwen4-35b-a3b-gguf-layout-and-t10-tp
description: Released Unsloth Qwen4 GGUF needs fused-tensor import fixes and performs best on four T10s with TP and fused MoE
type: project
---

**Why**

PR #400 predates the public Qwen4-35B-A3B GGUF. The released Unsloth UD-Q8_K_XL differs from its fixtures: QKV/gate, beta/alpha and HC down/inject are fused; the text header counts 41 blocks and duplicates block 40 although MTP is also standalone; the standalone MTP repeats token/head matrices; shared experts are BF16; and 32-row GDN beta/alpha Q8 matrices hit the MMQ `N % 128 == 0` restriction.

**How to apply**

Use `qwen3_8_flash_next_gguf` with official config/tokenizer resources and sources `gguf`, `ngram`, `vision`, `mtp`. Keep routed GGUF blocks, encode direct shared experts as Q8_0, and store Qwen4's small GDN beta/alpha projections as BF16. On 4xT10 use `--tensor-parallel --tensor-parallel-prompt-partials int8`, device experts, disk n-gram, INT8 KV, `--prefill-cublas`, and seven adaptive MTP drafts. Qwen4 rejects `--tensor-parallel-decode-partials`. Few-launch GGUF MoE now supports hidden 2048/width 512; keep verification at T<=8. This improved the fixed real-weight request from 54.4 pipeline tok/s to 87.6. The service is on port 8094 with model ID `qwen4-35b-a3b-ud-q8_k_xl`.

**Related**

[[qwen4-35b-a3b]] [[t10-prefill-two-piece-optimum]]
