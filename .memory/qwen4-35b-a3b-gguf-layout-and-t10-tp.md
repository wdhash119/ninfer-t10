---
name: qwen4-35b-a3b-gguf-layout-and-t10-tp
description: Released Unsloth Qwen4 GGUF needs fused-tensor import fixes and performs best on four T10s with TP and fused MoE
type: project
---

**Why**

PR #400 predates the public Qwen4-35B-A3B GGUF. The released Unsloth UD-Q8_K_XL differs from its fixtures: QKV/gate, beta/alpha and HC down/inject are fused; the text header counts 41 blocks and duplicates block 40 although MTP is also standalone; the standalone MTP repeats token/head matrices; shared experts are BF16; and 32-row GDN beta/alpha Q8 matrices hit the MMQ `N % 128 == 0` restriction.

**How to apply**

Use `qwen3_8_flash_next_gguf` with official config/tokenizer resources and sources `gguf`, `ngram`, `vision`, `mtp`. Keep routed GGUF blocks, encode direct shared experts as Q8_0, and store Qwen4's small GDN beta/alpha projections as BF16. The Q4 second shard is a symlink to the IQ4_NL engram table and converts through the same recipe. On 4xT10 use TP with INT8 prompt/decode partials, device experts, disk n-gram and `--prefill-cublas`. Few-launch GGUF MoE supports hidden 2048/width 512; keep the whole verification batch at T<=8. Deep tuning made `/public/llm/ninfer-qwen4-35b-a3b.sh` profile-based: balanced defaults to 131K, four lanes, MTP1 and rk4v4 (220 tok/s steady); long uses 262K, two lanes, MTP3, state=0 (148); throughput uses 32K, eight lanes, no MTP and rk4v4 (254); single retains 262K INT8 MTP7. Four lanes at 262K OOM even with state=0. Real-weight rk4v4 PPL was 6.57269 versus INT8 6.52286 (+0.76%). Qwen4Exp does not support the hybrid prefix cache; three anonymous/derived-session history variants all had zero hits, so do not claim prefix-cache speedup without a separate explicit-session test. The service uses model ID `Qwen4-35B-A3B` on port 8123; artifacts are under `/public/llm/models/qwen/ninfer-qwen4-35b-a3b-q4`. For a persistent launch from the harness use `nohup setsid -f` (PPID 1), not a plain background child or plain `setsid ... &`.

**Related**

[[qwen4-35b-a3b]] [[t10-prefill-two-piece-optimum]]
