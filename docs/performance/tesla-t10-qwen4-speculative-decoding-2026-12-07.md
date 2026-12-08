# Tesla T10 x4 / Qwen4-35B-A3B: what speculation costs, and why it loses here (2026-12-07)

Every speculative shape the artifact can run, measured on the live four-card mesh
(`--stage-layers 20,20`, rk4v4, one device state slot, `--concurrent-prefill
--decode-rounds-per-prefill 8`, uncensored UD-Q4_K_XL + Q8_0 engram, worktree build of `bff9356c4`).
Raw rows, the driver (`spec_probe.sh`, `drive.py`, `spec_table.py`) and the per-arm Prometheus
snapshots are under `profiles/bench/qwen4-opt-20261207/` (local).

## The ladder

Two decode phases per arm, in the same process: one request alone (128 tokens, greedy) and four
requests at once (per-lane rate), the second a maximally predictable boilerplate continuation
(`p5`) rather than a summary. Accept is the server's own counter,
`ninfer:draft_accepted_tokens_total / ninfer:draft_tokens_total`, read across the measured window.

| `--spec` | one lane, summary | one lane, boilerplate | four lanes, per lane | accept | weights resident |
|---|---:|---:|---:|---:|---|
| none | 81.7-82.3 (five runs) | 87.2 | 46.9-47.1 | - | 25.8 GiB |
| `mtp --draft-tokens 1` | 60.4-61.4 (six runs) | 64.0 | 28.4-29.3 | 0.78-0.81 | 26.9 GiB |
| `mtp --draft-tokens 1 --draft-min-p 0.9` | 61.0 | - | 28.5 | 0.81 | 26.9 GiB |
| `mtp --draft-tokens 2` | 50.5-51.1 | - | 9.2 | 0.46-0.50 | 26.9 GiB |
| `mtp --draft-tokens 4` | 36.0 | - | 7.3 | 0.24 | 26.9 GiB |
| `mtp --draft-tokens 4 --adaptive-mtp` | 46.3-46.5 | 52.3 | 8.5-8.6 | 0.32-0.36 | 26.9 GiB |
| `mtp --draft-tokens 4 --draft-min-p 0.8` | 50.4 | - | 9.9 | 0.43 | 26.9 GiB |

Speculation is a loss at every draft count, at one lane and at four, on creative and on boilerplate
output: the best MTP arm sits **26% under** `--spec none` single-stream and **39% under** at four
lanes. Both engine knobs do what they claim and neither closes the gap: `--adaptive-mtp` recovers
+29% over plain draft-4 (46.4 against 36.0) and `--draft-min-p 0.8` +40% (50.4), but the floor is the
draft pass, not the width.

The measurement noise floor, from eleven arms that accidentally ran the same configuration: single
stream 81.6-82.3 tok/s (0.4%), four lanes 46.7-48.8 (2%). Anything under 2% on this box is not
measurable, which bounds the Marlin and cuBLAS readings in
[the same-day report](tesla-t10-qwen4-vision-overlay-2026-12-07.md).

## Why it cannot pay here

The measured round cost: `--spec none` runs a round every 12.2 ms single-stream; with `--draft-tokens 1`
the round commits 1.8 tokens (accept 0.80) and takes 29.6 ms - **2.42x the time for 1.8x the output**,
which is the observed 0.74x. Break-even needs `(1 + accept) / 2.42 > 1`, i.e. an accept above 1.42, so
one draft can never pay against a draft pass that costs 1.4 target passes.

That cost is structural on this artifact and box, not a tuning miss:

* `draft()` is a separate engine pass from `verify()` (`src/models/qwen4_exp/executor.cpp:8044-8056`):
  the MTP block runs its own attention and FFN, and its head is the **split lm_head** run one column at
  a time per sequence (`run_divided_mtp_head`, line 8902: "a divided draft head reads one column a
  sequence"), bf16 over the 150k vocabulary. Each draft token is one more pass over that head, and the
  draft's keys and configs move through a pinned host staging buffer
  (`mtp_draft_configs` / `mtp_draft_keys` / `mtp_draft_staging`, lines 1184-1185), so drafts also
  serialise against the host.
* The verification slots themselves are cheap - the weights are read once per layer - but on a
  256-expert MoE each extra slot lights up more experts, so the verify batch grows in expert traffic
  rather than staying free. At four lanes that is visible: the round goes 21.2 ms to 62.6 ms
  (2.95x) for 1.8x the tokens.
* Boilerplate barely helps: on the most predictable continuation the accept rose only to 0.796, so the
  loss is not an accept-rate artifact of the benchmark prompt.

The drafter that would break the sequential per-token cost - a block drafter proposing N tokens in one
pass (DFlash2, as basalt's `tools/convert/dflash2_attach.py` packs it and Strata hosts it) - is
compiled into this engine (`--spec dflash2`) but **no Qwen4 drafter exists on this box**: the artifact's
own header carries no `dflash2` section (checked against its `components.text.config`), and
`qwen4_exp::validate_dflash2_weights` requires one. The only drafter packs on the disk belong to the
Qwen3.8-27B line (`/public/llm/models/qwen/swift-qwen3.8-27b-abli-nvfp4-dflash2/dflash2`). The
n-gram copier is not an alternative: `options.ngram_draft_tokens` is read by other families and appears
nowhere in the Qwen4 executor, and `--spec ngram` and `--spec hybrid` are rejected here as invalid
backends - on this family "hybrid" means `--spec mtp --ngram-draft-tokens N`, which was measured above
in the same family of numbers.

## What to run

`--spec none`, which is what both mesh-long and mesh-max ship: it is 26% faster single-stream, 39%
faster at four lanes, and it does not load the MTP block (1.1 GiB per rank: 25.8 against 26.9 GiB
resident), which is what makes the 512K and 576K rungs fit at all. If a deployment wants drafts
anyway, the best measured shape is `--spec mtp --draft-tokens 1` (single lane 61 tok/s) and the gate
`--draft-min-p 0.8` is worth having on top of a wider ladder, but no combination reached
`--spec none`. Re-measure this if a Qwen4 block drafter ever ships: the arithmetic flips as soon as a
draft pass costs less than `accept` target passes.
