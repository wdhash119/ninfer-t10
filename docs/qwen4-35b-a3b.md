# Qwen4-35B-A3B

NInfer runs Qwen4-35B-A3B as a form of [Qwen3.8-Flash-Next](qwen3-8-flash-next.md)
(`Qwen4ExpForCausalLM`): the same blocks of Gated DeltaNet and Qwen Sparse Attention behind a
four-stream hyper-connection residual, a hashed n-gram embedding (PLE), a routed MoE with a shared
expert in every block and an MTP block, at hidden 2048 instead of 2560. It uses the family's load,
executor, Engine core, frontend, n-gram table, context cache, expert placements, CPU share, MTP
drafting, pipeline stages and tensor parallelism.

Qwen4-35B-A3B was released on 2026-12-04; the release and its Unsloth GGUF are supported. The
following paragraphs retain the pre-release provenance of the geometry. transformers implements
the family as
Qwen4 MoE since its pull request 51678 (merged 2026-12-03; `Qwen4MoeConfig`,
`Qwen4MoeForConditionalGeneration`, model types `qwen4_moe` and `qwen4_moe_text`): Flash-Next's
mathematics under these names, with PLE optional. The FP64 reference matches it
([checks](qwen4-dense.md#checks-against-transformers)). optimum-intel's pull request 2173 and
OpenVINO GenAI's pull request 5139 (both open on 2026-12-03) export and run `qwen4_moe` as
Flash-Next too. transformers' config defaults (Flash-Next's 512 experts, ten a token, at hidden 2048
with hyper-connection rank 320 and 4 indexer heads of 256) are not the internal checkpoint's values
below, and the engine does not implement them. The text config comes from code written against the
internal checkpoint (`Qwen/Qwen4-35B-A3B-1118`, BF16): AMD's sgl-amd-mono pull request 227,
withdrawn on 2026-11-30, whose commits GitHub's Git data API still returns, copies the fields its
kernels are built for (`sgl_amd_mono/qwen4_35b_a3b/__init__.py` at 4ba7ee6), and AMD's aiter pull
request 8940 and SGLang's draft pull request 54234 agree with it. It is the Flash-Next architecture
(transformers' `Qwen4MoeForConditionalGeneration`) with 40 layers (30 Gated DeltaNet, 10 QSA),
hidden 2048, 16 query heads of 256 over 2 KV heads, Gated DeltaNet 16 key heads and 32 value heads
of 128, 256 routed experts of width 512 with eight a token beside a shared expert of the same width,
hyper-connections of rank 256, Flash-Next's indexer, a PLE embedding of 2048 before the second
layer, a native context of 1,048,576 positions, an MTP layer and image input; its tests give the
vocabulary (248,320) and the EOS token (248044). No source gives the n-gram table's size
(`ngram_vocab_size_base`) or the Vision tower, and only the pull request's kernel test names a
rotary base (Flash-Next's 1e7, 64 of 256 dimensions rotated). Its "105 GB of BF16 weights" on one
GPU leave about 33 GB beside the other 72 GB of the text model and MTP block, the size of a table of
about 8 million base rows of 16 heads of 128 (Flash-Next: 20 million rows, 102.4 GB); that holds
only if the 105 GB include the table. The synthetic checkpoint below takes Flash-Next's values; the
converter reads the release's from its config. Until a release exists, the code is checked on a
synthetic checkpoint of that geometry ([checks](#checks-on-a-synthetic-checkpoint)); a release whose
config or tensor names differ needs the converter and the config parser adjusted, and its weights
need the checks below. The released config and GGUF confirmed these values, including the 10
million-base-row n-gram table and the 1152-wide Vision tower.

The internal checkpoint's tokenizer at its root has no Jinja chat template: a remote-code
`Qwen4Tokenizer` over a tiktoken vocabulary renders the messages in Python. It reads
`enable_thinking`, refuses other template keys, and renders reasoning effort `high` with thinking on
or unset (`low` is its other level). The original Qwen4 MoE checkpoints that optimum-intel exports
also carry a `tokenizer-compat` folder with a regular tokenizer and its chat template. Where the
root has no `tokenizer.json`, the converter takes the tokenizer, its config and the chat template
(`chat_template.jinja`, or the config's `chat_template`) from that folder; a release with neither
needs its template written out before conversion.

### Chat template

The compatibility template (llama.cpp ships it as `models/templates/Qwen4-35B-A3B.jinja`; the
frontend tests pin it in `tests/fixtures/qwen4`) opens every prompt with the system message
`Reasoning effort is set to xhigh|high|low|off.`, puts a caller's system message in a second
system turn, writes a closed turn as `<think>R</think>C` with tool calls right after `C` and no
line breaks, and opens the answer with `<think>` (`<think></think>` with thinking off). The native
Qwen4 renderer of vLLM's draft [pull request 71659](https://github.com/vllm-project/vllm/pull/71659)
writes the same layout and keeps `<think>`, `</think>`, `<tool_call>` and `</tool_call>` as special
tokens. The frontend reads this compact layout from the template at startup (the thinking-off
generation prompt ends with `<think></think>`):

- the model's `</think>` token closes its reasoning whatever follows it, the same text spelled by
  other tokens stays reasoning;
- a thinking budget or the reasoning-loop guard's `conclude` closes the reasoning with the
  early-close guidance and that token;
- a request's effort renders as the nearest one the template accepts: `minimal` as `low`, `medium`
  as `high`, `max` as `xhigh`, `none` and disabled thinking as `off`.

## What the engine accepts

`tools/convert/qwen4_exp.py` reads the checkpoint's `config.json` under Flash-Next's architectures
or `Qwen4MoeForConditionalGeneration` / `Qwen4MoeForCausalLM`, with the text `model_type`
`qwen4_exp_text`, `qwen4_moe_text` or `qwen4_moe` (transformers' names), and writes Flash-Next's
text config; `src/models/qwen4_exp/config.cpp` checks it. A MoE text config at hidden
2048 must have:

| Field | Accepted |
|---|---|
| `hidden_size`, `hc_lowrank`, `hc_count` | 2048, 256, 4 |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 16 query heads of 256 over 2 KV heads |
| `linear_*` | Gated DeltaNet with 16 key heads and 32 value heads of 128, a convolution of 4 |
| `indexer_*` | Flash-Next's: 4 indexer heads of 128, one key head, compression 4, budget 2048 |
| `num_experts`, `num_experts_per_tok` | 8 to 512 routed experts (the release: 256), eight a token |
| `moe_intermediate_size`, `shared_expert_intermediate_size` | 512 and 512 |
| `ple_layer_ids` and the PLE fields | none (an empty or absent list: the converter leaves the PLE and n-gram fields out, and the model has no table), or one Gated DeltaNet layer (the internal checkpoint: the second) with an embedding of 2048 from 16 n-gram heads of 128 (eight of each order, n-grams of 3) and a convolution of 4 |
| `output_gate_type` | `"sigmoid"` (the internal checkpoint) or `"silu"`; absent or null is `hidden_act` (SiLU), as in transformers |
| `latent_moe` | refused (Edge0's latent experts exist at 2560 only) |

## Converting

Two recipes read the safetensors checkpoint; the GGUF recipe below imports the released quant. Both write the attention, Gated DeltaNet and
embedding Q8, the head Q6 and the n-gram table as FP8 rows; they differ in the experts:

| Recipe | Routed and shared experts | Routed experts of the 40 layers | Placements |
|---|---|---|---|
| `qwen3_8_flash_next` | gate and up Q4, down Q5, the shared expert Q8 (native rows) | about 18.5 GB | the device or pinned host memory, with the CPU share |
| `qwen3_8_flash_next_q8` | GGUF Q8_0 banks (8.5 bits a weight), the MTP block's too | about 34.2 GB | every placement: the device, pinned host memory or the artifact's files (`--expert-residency disk`), the CPU share, tensor parallelism |

The sizes are computed from the geometry (32.2 billion routed-expert weights). Disk residency and
tensor parallelism run GGUF block banks only, so the first recipe's experts take neither. The
n-gram table's rows hold 128 values (130 bytes as FP8 rows); their count follows the release's
`ngram_vocab_size_base`.

```bash
# Text, MTP block and the n-gram table in one file, experts as GGUF Q8_0 banks:
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-ninfer-v3.ninfer
```

`--components text` writes the model without its table, and `--components ngram` the table
artifact, as for Flash-Next. A model without PLE converts with `--components text,mtp` and has no
table.

The released Unsloth split GGUF imports without re-quantising its routed experts. Its text GGUF
also carries a duplicate trailing MTP block; the text component excludes it and the standalone
MTP GGUF supplies the `mtp` component. The converter accepts its fused QKV/gate, beta/alpha and
HC down/inject tensors. It encodes the BF16 shared experts as GGUF Q8_0 and stores the 32-row GDN
beta/alpha projections as BF16, because the MMQ prompt kernel requires a multiple of 128 rows.
Keep the official model's config and tokenizer resources (including `tokenizer-compat`) in
`models/Qwen4-35B-A3B`:

```bash
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_gguf \
  --components text,ngram,vision,mtp \
  --source gguf=models/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  --source ngram=models/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf \
  --source vision=models/mmproj-F16.gguf \
  --source mtp=models/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --device cpu --rows-per-chunk 65536 --out models/qwen4-35b-a3b-ud-q8_k_xl.ninfer
```

## Running

The [Flash-Next guide](qwen3-8-flash-next.md#run) applies: one GPU with every expert, the experts
in pinned host memory with a device cache (`--expert-residency host`) or in the artifact's files
(`--expert-residency disk`), the CPU share of a decode call's misses (`--expert-dma-share`), MTP
drafting (`--spec mtp`), pipeline stages (`--devices`) and tensor parallelism (`--tensor-parallel`:
Gated DeltaNet key heads, sparse-attention KV heads and routed experts), every Flash-Next
`--kv-dtype`, one to 64 concurrent requests and the context cache. Disk residency and tensor
parallelism run GGUF block banks: both `qwen3_8_flash_next_q8` and the converted GGUF satisfy that
requirement ([Converting](#converting)).

What differs at hidden 2048:

- The GGUF experts' few-launch decode form has compile-time geometry for both hidden 2560/width
  640 and hidden 2048/width 512. Up to eight tokens take it; larger verification calls use the
  staged kernels. The native experts of `qwen3_8_flash_next` have kernels of their own geometry.
- A KV head of the sparse attention serves eight query heads. Prompt calls of more than eight
  tokens attend on tensor cores where that measured faster than the SIMT kernel
  ([measurements](#prompt-attention-on-tensor-cores)).
- The released `mmproj-F16.gguf` converts as the model's own 1152-wide, 27-layer Vision tower.
  Enable it with `--vision`; text-only serving leaves it disabled.
- On four Tesla T10 cards, TP uses every card on every layer and substantially outperforms four
  pipeline stages for one stream. With device experts, disk n-gram rows, INT8 KV and prompt
  partials, `--prefill-cublas` and seven MTP drafts, the same real-weight request improved from
  54.4 to 87.6 decode tok/s. See the [T10 Qwen4 measurements](performance/tesla-t10-qwen4-2026-12-04.md).

## Checks on a synthetic checkpoint

[`qwen4_synthetic.py`](../tools/reference/qwen4_synthetic.py) `--model a3b` writes a safetensors
checkpoint of the geometry above with seeded random weights from Flash-Next's config
(`tests/fixtures/qwen4_exp`): PLE on layer 1, 256 experts, the MTP block. The checks below ran on
eight of its 40 layers (Gated DeltaNet in layers 0-2 and 4-6, QSA in 3 and 7; 17 GB of BF16).

```bash
python3.11 -m tools.reference.qwen4_synthetic --model a3b --layers 8 --out models/a3b-synth \
  --tokenizer models/Qwen3.6-35B-A3B
python3.11 -m tools.convert --model models/a3b-synth --recipe qwen3_8_flash_next \
  --components text,mtp,ngram --source ngram=models/a3b-synth --out models/a3b-synth.ninfer
```

Results on two RTX 3090s at 350 W, their default limit (driver 580.178.04, CUDA 13.4.3, the build
for `75;80;86;89;120a`, 2026-12-01):

| Check | Result |
|---|---|
| Op and model tests at the A3B geometry against their FP64 oracles: the router, the native, GGUF and CPU experts, expert misses, hyper-connections, PLE injection, sparse attention with groups of eight, the indexer | pass; on 2026-11-30, before the n-gram rows took 128 values, also on an RTX 5060 Ti (180 W of 180 W, driver 580.159.03) and an RTX 2080 Ti (250 W of 250 W) |
| A 4-layer slice (PLE on layer 1, QSA in layer 3) in BF16 against the FP64 reference (`tools.reference.qwen4_exp --compare`, prefixes of 128 and 2,112 tokens, 16 steps each) | logits relative L2 2.75-3.17e-3 and KL 0.90-1.33e-4 at 30 of 32 steps, 8.3e-3 and 3.2e-4 at two; the top-1 token differs at 2 steps (FP64 margins 0.0041 and 0.034) |
| The same slice in the `qwen3_8_flash_next` recipe | relative L2 2.58-2.95e-2, KL 2.4-3.3e-3; top-1 differs at the first of those 2 steps |
| `ninfer_qwen4_exp_generate_real`, the 8-layer artifact on one GPU and as two stages | pass |
| `ninfer-perplexity`, 1,900 tokens of wikitext, `qwen3_8_flash_next` | mean NLL 16.062116-16.062979 over `bf16`, `bf16p`, `fp16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `rk4v4` and `rk8v4`; `bf16` 16.062581, and `bf16p`, host experts, host experts with a CPU share of 0.5 and two stages equal to it |
| The same in `qwen3_8_flash_next_q8`, `bf16` | 16.062481 with experts on the device, on the host, on disk and on the host with a CPU share of 0.5, and as two stages; 16.063116 with tensor parallelism over both cards |
| `ninfer`, `qwen3_8_flash_next_q8`, a 2,765-token prompt | completes with tensor parallelism and MTP over both cards, and with disk experts |
| `ninfer_qwen4_exp_engine_real`, `qwen3_8_flash_next_q8` as two stages, MTP with 1, 4, 8 and 15 drafts | pass except the check that needs a trained model (below); a restarted Engine resumes from the 700-token prefix its disk tier kept; with tensor parallelism the first token of a three-chunk prompt is the two stages' |
| `ninfer-serve` with the context cache, a 1,574-token prompt three times | 1,557 and 1,567 prompt tokens reused |

At the two steps whose top-1 token differs, the logits' error is that of the other steps, and no
router ranks its eighth and ninth experts closer than 7.9e-3 of the mean of its top eight logits
(the median over all positions is 3.7e-3): the two tokens are near a tie in the logits themselves.
The two steps of 8.3e-3 are the same token after both prefixes; there layer 0's router ranks those
experts 1.3e-4 apart, a near tie consistent with the engine routing that token to another expert
than the reference does, which these checks do not prove.

Random weights do not check what a trained model does. The MTP block's drafts are not accepted
(0 of 186 in the `ninfer` run with tensor parallelism), so `--spec mtp` decodes slower than plain
decoding here, and the reference never draws its EOS token in 256 tokens (`the default EOS token
actually terminates the reference` fails). The speed of eight layers of random weights says
nothing about the 40-layer model and is not given.

## Prompt attention on tensor cores

A prompt call of more than eight tokens attends on tensor cores or on the SIMT kernel by the
cache's storage and the card's generation, as the sparse-attention kernel measured both at eight
query heads per KV head (two KV heads, 1,024 queries over 2,051 positions, the median of 20 runs
each). SIMT time over tensor-core time, above 1 where tensor cores are faster:

| Storage | RTX 3090 | RTX 5080 | RTX 2080 Ti |
|---|---|---|---|
| `bf16` | 2.26 | 2.59 | 0.28 |
| `fp16` | 1.37 | 1.51 | 1.34 |
| `bf16p` | 1.12 | 1.03 | 0.23 |
| `int8`, `rk8v4`, `fp8`, `k8v4`, `nvfp4` | 0.84-0.89 | 0.78-0.86 | 1.21-1.36 |
| `rk4v4`, `rk4v4-e8`, `rk2v4-e8` | 0.82-0.84 | 0.74-0.78 | 1.17-1.24 |

Ampere and Blackwell cards take tensor cores for `bf16`, `fp16` and `bf16p`; Turing cards for every
storage that the kernel decodes to FP16 tiles (all but `bf16` and `bf16p`, whose BF16 MMAs Turing
emulates). Volta emulates every MMA and keeps the SIMT kernel. The RTX 5080's `bf16p` margin is 3%.
