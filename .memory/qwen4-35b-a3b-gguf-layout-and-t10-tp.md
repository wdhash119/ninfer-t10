---
name: qwen4-35b-a3b-gguf-layout-and-t10-tp
description: Released Unsloth Qwen4 GGUF needs fused-tensor import fixes and performs best on four T10s with TP and fused MoE
type: project
---

**Why**

PR #400 predates the public Qwen4-35B-A3B GGUF. The released Unsloth UD-Q8_K_XL differs from its fixtures: QKV/gate, beta/alpha and HC down/inject are fused; the text header counts 41 blocks and duplicates block 40 although MTP is also standalone; the standalone MTP repeats token/head matrices; shared experts are BF16; and 32-row GDN beta/alpha Q8 matrices hit the MMQ `N % 128 == 0` restriction.

**How to apply**

Use `qwen3_8_flash_next_gguf` with official config/tokenizer resources and sources `gguf`, `ngram`, `vision`, `mtp`. Keep routed GGUF blocks, encode direct shared experts as Q8_0, and store Qwen4's small GDN beta/alpha projections as BF16. The Q4 second shard is a symlink to the IQ4_NL engram table and converts through the same recipe. On 4xT10 use TP with INT8 prompt partials, device experts, disk n-gram, INT8 KV, `--prefill-cublas`, and seven adaptive MTP drafts. Upstream 2026-12-05.1 also accepts INT8 decode partials; earlier Qwen4 builds rejected that option. Few-launch GGUF MoE supports hidden 2048/width 512; keep verification at T<=8. The fixed request improved from 54.4 pipeline tok/s to 87.6, then measured 100.1 with upstream 2026-12-05.1 and UD-Q4_K_XL. The optimized `/public/llm/ninfer-qwen4-35b-a3b.sh` serves model ID `Qwen4-35B-A3B` on port 8123 with 262K context, Vision and one concurrency; four concurrent MTP7 lanes OOM on T10. Its artifact is under `/public/llm/models/qwen/ninfer-qwen4-35b-a3b-q4`. For a persistent launch from the harness use `nohup setsid -f` (PPID 1), not a plain background child or plain `setsid ... &`.

**Related**

[[qwen4-35b-a3b]] [[t10-prefill-two-piece-optimum]]
