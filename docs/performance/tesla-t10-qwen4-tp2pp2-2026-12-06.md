# Qwen4-35B-A3B 2TP+2PP on 4×Tesla T10（2026-12-06）

## Interface

`--tensor-parallel --devices 0,1,2,3 --stage-layers 20,20 --spec none` creates two stages of 20
layers, with TP ranks 0/1 and 2/3. Equal group sizes and equal local tensor-split proportions are
required. The existing TP4 (no stage layers) and PP4 (no TP) paths remain separate.

TP+PP accepts `--spec none` and `--spec mtp`. DFlash2, DSpine, latent MoE and dense Qwen4 remain
rejected; the MTP block runs with tensor parallelism inside the last stage rather than falling back
to a single physical rank.

## Implementation

- `Model::tensor_group_size()` derives TP width from physical ranks / stages; `head_rank()` is the
  last stage's physical leader, while `head_stage()` is used for segment planning.
- `TensorParallelExchangeOptions::{rank_offset,rank_count}` selects a contiguous subset of the
  same `DeviceContext`, preserving the callers' streams and events. Each stage has its own
  exchange and slot pools.
- MoE banks are bound per stage, with only that stage's layers materialised. `Model::moe_weights`
  selects the stage's bank and `make_rank_table` checks the physical bound rank.
- Non-owned stages do not construct layer weight plans. GDN pools and GDN/QSA replay-local indices
  are per physical rank; snapshots remain in global physical-rank order.
- PP boundaries call the existing `cross()` from the source leader to every destination rank.
  Head links use unique ownership and `(source, head)` direction; the whole head has a full replica
  on the last stage leader for `run_whole_head`.
- `NINFER_DEBUG_TP_MESH=1` is an optional, default-off trace of stage/layer/exchange/head events.
- Pipeline MTP weights are bound before `resolve_weights()`, one plan per last-stage local rank.
  Attention/HC/fc/router/shared-expert replicas use physical ranks, while expert ranges and head
  links use local ranks. `MtpWeights::tensor_share` keeps the MTP block's own expert count.
- MTP QSA writes an FP32 partial before the attention exchange (not a BF16 whole output); MoE uses
  the existing `run_moe_share` path and FP32 reduction. Small draft graphs distribute activations
  with capture-safe `StageLink`s; wide eager catch-up passes use direct peer copies.
- Each last-stage rank owns its MTP KV/indexer tail, pending HC stack and draft scratch tail.
  Snapshot/image/reset/restore iterate those states in local-rank order. The duplicate whole MTP
  block formerly bound on physical rank 0 is not loaded for tensor-parallel pipelines.

The real model initially exposed and these tests now cover: Binder full-object/shard conflicts,
stream ownership, local-vs-global rank events, stage-specific MoE tables, GDN/QSA scratch, snapshot
layout, head link direction and CUDA graph leader streams.

## Correctness

The real UD-Q4_K_XL engine test (`ninfer_qwen4_exp_engine_real`, four devices, stage layers 20,20)
completed prefill and eight-token generation without CUDA or host errors. TP4 and PP4 controls were
also run. TP groups may change reduction order, so the test keeps the existing first-token check
rather than requiring later greedy tokens to match PP byte for byte.

A serving request with Vision, rk4v4, cuBLAS, INT8 prompt/decode partials and a 4,096-token prefill
chunk produced a coherent Chinese answer and stopped normally.

The mesh+MTP1 engine regression passes first-token and eight-token checks; TP4+MTP and mesh
spec-none controls also pass. `ninfer_qwen4_exp_generate_real` with three drafts passes its full
mesh suite in eager and CUDA Graph modes, including speculative repeat/facts, forced-wrong drafts,
snapshot/image continuation, packed batches and K/V-only replay. Its mesh mode is enabled with
`NINFER_QWEN4_EXP_DEVICES=0,1,2,3 NINFER_QWEN4_EXP_STAGE_LAYERS=20,20`.

A separate Chinese greedy/logprob smoke exposed malformed output under MTP. Reverting temporarily
to unmodified HEAD reproduced the same issue on TP4+MTP, while mesh spec-none stayed coherent, so
this is an existing MTP-path issue rather than a mesh-only regression. `PROFILE=mesh-mtp` therefore
remains an opt-in configuration, not the production default; do not use the malformed-output smoke
as evidence that MTP is ready to replace the default.

## Performance

Fixed 256-token streaming chat, real Q4, TP4 vs 2TP+2PP, both using 131K/4-way rk4v4 where noted:

| Configuration | Clients | Aggregate tok/s | Steady tok/s | TTFT p50 | ITL p50 / p99 |
|---|---:|---:|---:|---:|---:|
| TP4, MTP1 | 1 | 101.4 | 111.9 | 249 ms | 14.4 / 18.4 ms |
| TP4, MTP1 | 4 | 184.4 | 218.7 | 583 ms | 32.5 / 51.5 ms |
| 2TP+2PP, no MTP | 1 | 79.2 | 84.9 | 230 ms | 11.5 / 14.2 ms |
| 2TP+2PP, no MTP | 2 | 122.6 | 134.3 | 190 ms | 14.6 / 17.4 ms |
| 2TP+2PP, no MTP | 4 | 165.7 | 189.5 | 571 ms | 20.7 / 40.6 ms |

The comparable earlier TP4 no-MTP/rk4v4 arm measured 167.5 steady tok/s at four clients; 2×2 is
about 13% faster in that arm. TP4+MTP remains the better balanced configuration at 218.7. The
mesh's full head replica raises weights to about 29.6 GiB, and the capacity log reported about
3.53 GiB free on the most constrained card. Single-stream mesh is slower, so use TP4+MTP for one
stream and 2×2 only for concurrent spec-none workloads.

Raw results are under
`/public/llm/models/qwen/ninfer-qwen4-35b-a3b-q4/tuning-2026-12-05/mesh-tp2pp2/`.

## Re-check after the 2026-12-06 upstream merge

The same launch (`PROFILE=mesh`, 131K / 4-way / rk4v4 / spec none / `--stage-layers 20,20`) was
started on the merged tree (`5894379`, upstream `009f86c48` = `2026-12-05.6`). It came up in 32.3 s
with the capacity line unchanged — KV 524,288 tokens, 4.40 GiB free on the constrained card, both
stages measuring their own tensor-parallel exchange — and served `tools/bench/serve_load.py` chat
profile, 256 tokens per request, a nonce per request so no prefix is shared, after a 1,600-token
warmup:

| Configuration | Clients | Aggregate tok/s | Steady tok/s | TTFT p50 | ITL p50 / p99 |
|---|---:|---:|---:|---:|---:|
| 2TP+2PP, no MTP, merged | 1 | 81.5 | 85.7 | 166 ms | 11.5 / 14.2 ms |
| 2TP+2PP, no MTP, merged | 2 | 128.2 | 141.4 | 195 ms | 14.0 / 17.3 ms |
| 2TP+2PP, no MTP, merged | 4 | 171.7 | 197.3 | 568 ms | 20.0 / 39.1 ms |

Against the table above that is +1.0% at one client and +5.3% / +4.1% at two and four, with TTFT
flat (568 ms against 571 ms at four clients). This re-check drove a live instance through the
serving port with `serve_load.py` rather than the `run_serve_concurrency.py` rig that produced the
table, so treat it as a regression gate for the merge, not as a replacement for those rows. The
stored T10 route catalog (`b5ec17354a974e7f`, 125 keys) was accepted by the merged engine, so no
recalibration was required; it was measured again only because the cards were idle anyway (125 keys,
102 routed off the compiled route, 242.6 s). Raw rows are under
`/public/llm/models/qwen/ninfer-qwen4-35b-a3b-q4/tuning-2026-12-05/mesh-postmerge-20261206-upstream-5894379/`.

## TP+PP MTP re-check

With the same 131K/4-way rk4v4 serving geometry, KV capacity remains 524,288 tokens (131K per
request at four-way concurrency). Removing the unused rank-0 MTP copy lowers device 0 weights from
8.25 to 7.40 GiB and raises the constrained-card startup free space from 3.53 to 4.39 GiB.

| Configuration | Clients | Steady tok/s | Notes |
|---|---:|---:|---|
| 2TP+2PP, no MTP | 1 / 2 / 4 | 82.9 / 132.5 / 187.8 | one run |
| 2TP+2PP, no MTP | 4 | 187.4 / 186.6 | repeats |
| 2TP+2PP, MTP1 | 1 / 2 / 4 | 84.3 / 155.3 / 216.1 | first run |
| 2TP+2PP, MTP1 | 1 / 2 / 4 | 84.5 / 153.3 / 185.4 | after weight de-duplication |
| 2TP+2PP, MTP1 | 4 | 187.5 / 197.3 | repeats |
| 2TP+2PP, adaptive MTP3 | 1 / 4 | 69.0 / 62.8 | rejected: slower |

MTP1's four-client range was 185.4-216.1 (median about 192.4), against 186.6-187.8 for spec-none;
acceptance-driven variation exceeds any reliable four-client gain. MTP3 is clearly worse. Keep
mesh spec-none as the default and use MTP1 only as an experimental arm. Raw rows are in
`mesh-mtp*-20261206`, `mesh-none*-20261206` and `tp4-mtp-current-20261206` under the tuning
directory; engine/state logs are beside the artifact.

## Residency and long context

A subsequent residency pass removed weights that a mesh never executes: the duplicate whole head on
physical rank 0, head shares outside the last stage, and embeddings outside the first stage (except
the pipeline MTP leader, which still needs its own). Spec-none weights are now 6.82 / 6.00 / 7.09 /
6.70 GiB on devices 0-3, down from 7.40 / 6.20 / 7.35 / 6.96 GiB. Mesh spec-none, mesh+MTP and
TP4+MTP real engine regressions all pass after this change.

The freed memory is usable without lowering KV precision. All these are four-lane rk4v4 startups:

| Per-request context | Total KV | Reported free |
|---:|---:|---:|
| 131K | 524,288 | 4.98 GiB |
| 196K | 786,432 | 4.33 GiB |
| 262K | 1,048,576 | 3.60 GiB |
| 320K | 1,310,720 | 2.80 GiB |
| 384K | 1,572,864 | 2.09 GiB |
| 448K | 1,835,008 | 1.33 GiB |
| 512K | 2,097,152 | 623.6 MiB |

The 512K configuration completed a cold 450,067-token needle request (zero reused tokens), answered
`493817`, and sustained 2,352.9 prefill tok/s over 191.28 seconds. Four concurrent 16K-token
document requests also completed without errors. `PROFILE=mesh-long` selects this optional 512K,
four-lane configuration; `PROFILE=mesh` retains the lower-latency 131K default. Operators needing
more headroom can override `--max-context 393216` (384K).

Cold 16K prefill A/Bs kept the existing 4,096-token chunk and INT8 prompt partials: 4,096 tokens
5.783 s, 2,048 tokens 5.753 s (only 0.5%, not significant), 1,024 tokens 6.416 s, and BF16 partials
5.891 s. Packed prompt spans are still disabled under tensor parallelism because their planes and
layer-major execution need TP-aware allocation; do not enable that path as a context or prefill
shortcut.

## Launch

`PROFILE=mesh /public/llm/ninfer-qwen4-35b-a3b.sh` selects 131K, four concurrent requests,
rk4v4, one device checkpoint slot and `--stage-layers 20,20 --spec none`. The API key and port
remain configurable as before. `PROFILE=mesh-mtp` selects the same capacity and mesh with MTP1 for
further investigation; it is not the default because its throughput gain is not stable and the
pre-existing Chinese MTP smoke described above remains open. `PROFILE=mesh-long` selects 512K per
request at four-way concurrency with spec-none; the same API key and port settings apply.
