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

A separate Chinese greedy/logprob smoke exposed malformed output under MTP, on TP4 as well as on
the mesh; mesh spec-none stayed coherent, so it read as an existing MTP-path issue rather than a
mesh regression. It was one, and it is fixed: see [MTP replay state fixed](#mtp-replay-state-fixed)
below, which also supersedes the throughput conclusion in this section.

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
directory; engine/state logs are beside the artifact. Those MTP1 rows were measured with the wrong
verification state described below, so their acceptance figures mean little; the corrected serving
numbers are in [MTP replay state fixed](#mtp-replay-state-fixed).

## MTP replay state fixed

`--spec mtp` turned greedy output into runs of `.`, `(`, CJK fragments and digits on both TP4 and
2TP+2PP, at every context length, while the identical launch with `--spec none` answered cleanly —
and the log still reported about 90% draft acceptance, because the target wanted `.` and the MTP
block agreed with it. High acceptance was hiding a wrong verification, not an unlucky drafter.

A probe on the real artifact separated the paths: from one prompt snapshot, `273 12` decoded one
token at a time gives `12, 15`; a single two-token `Executor::forward` of the same pair also gives
`12, 15`, so the wide tensor-parallel call, its exchanges and CUDA Graphs are fine; `Executor::verify`
of the same pair from the same snapshot gave `877, 16`. Layer traces put the first divergence in
layer 1's Gated DeltaNet — its Q/K/V, gates, convolution history and state read back identical on
every rank, and only the three ranks after the first produced a different output.

The state pools are per rank and every rank indexes its own: `RankState::gdn_local` maps a layer to
that rank's slot in its pool, and both the ordinary decode path (`state.ssm`, allocated from it) and
the commit fold go through that map. `gdn_part()` instead took the verification's recurrent states
from `Executor::Impl::gdn_local[index]`, the executor-level map, which is the layer's index in the
*first* rank's pool. Rank 0 agrees with itself, which is why the defect looked confined to the later
ranks; on this artifact layer 1 is pool entry 0 under the executor map and entry 1 under every
rank's own map, so the verification conditioned on another layer's state. The anchor column is then
already wrong, so the round "accepts" its own garbage. `rank.gdn_local[index]` fixes TP4 and the
mesh at once; `gdn_local` and `qsa_local` stay as they are, since the indexer side already reads the
per-rank map.

With the fix, `ninfer_qwen4_exp_generate_real` at one draft reports `SAME speculative versus plain`
for every prompt — short answers, the 96-token water-cycle prose, the 4,463-token needle, batched,
packed and after snapshots — in CUDA Graph and eager mode, under `NINFER_QWEN4_EXP_STAGE_LAYERS=40`
(TP4), `=20,20` (mesh) and the plain four-stage split. `ninfer_qwen4_exp_engine_real` prints the
same eight tokens over TP4 and PP4: `273 12 15 15 15 15 15 15`. The probe is kept as
`check_wide_verify` in that test (the old map fails it: `DIFF ... wide=877,16`), and two GDN op
cases were added at the A3B TP4 share — four key heads, eight value heads, verify width 2 — to
`gated_delta_net_replay_record` and `gdn_replay_fold`, which pass on each of the four cards.

Serving, 131K per request, four lanes, rk4v4, greedy, 96 tokens per request:

| Configuration | Single-stream decode | Per lane at four clients | Four-lane wall |
|---|---:|---:|---:|
| TP4, MTP1 | 118.6 tok/s | 43.7-54.6 | 2.48 s |
| TP4, no MTP | 97.4 tok/s | 37.0-44.2 | 2.81 s |
| 2TP+2PP, MTP1 | 102.2 tok/s | 44.4-58.0 | 2.40 s |

MTP1 answers byte for byte what spec-none answers: five requests (Chinese and English, single and
four-way) hashed identically in both arms, so the +21.8% single-stream decode and the 11.7% shorter
four-lane batch are gains and not drift. The uncensored Q8-engram artifact behaves the same (124.4
tok/s single-stream, 45.7-54.2 per lane, same hashes as its own spec-none run on the shared
prompts). Acceptance runs 72.6-90.9% across those requests, so keep reading the counters next to
the text.

`PROFILE=balanced` (`--spec mtp --draft-tokens 1`) is the launcher default again and
`PROFILE=mesh-mtp` is a supported arm rather than an experiment. Two launcher traps remain:
`--invariant-attention` refuses Qwen4Exp artifacts outright, and appending `--spec none` to a
balanced launch aborts startup because the profile's `--draft-tokens 1` is left behind — spell the
flags out or pick a spec-none profile.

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
remain configurable as before. `PROFILE=mesh-mtp` selects the same capacity and mesh with MTP1, now
a measured arm rather than an experiment: it answers what spec-none answers and trades one-stream
latency for throughput. `PROFILE=mesh-long` selects 512K per request at four-way concurrency with
spec-none; the same API key and port settings apply.
