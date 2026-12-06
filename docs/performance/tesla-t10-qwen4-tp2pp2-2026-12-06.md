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

## Four lanes, measured end to end

A launcher-shaped pass — warm-up, one cold 19,510-token prompt, a 96-token single-stream decode,
four mixed concurrent decodes (192/128/96/32 tokens), four concurrent 4,894-token prefills, and, in
its own run, four concurrent 16,059-token prefills — against the uncensored artifact with the
committed binary. The six TP4 arms hash every response identically to one another; the three mesh
arms hash identically to one another and differ from TP4 the way two different reductions do. The
pipeline-only arm differs from both. Steady numbers, greedy, `temperature 0`:

| Configuration | 19.5K cold prefill | one stream | four mixed decodes | four 4.9K prefills | four 16K prefills |
|---|---:|---:|---:|---:|---:|
| TP4, MTP1, 4096 / rounds 8 | 10.75 s (1,814 tok/s) | 128.5 tok/s | 2.78 s | 12.26 s (1,597) | 35.5 s (1,810) |
| TP4, chunk 2048 | 11.24 s (1,735) | 127.9 | 2.72 s | 12.77 s (1,533) | — |
| TP4, rounds 4 | 10.70 s (1,824) | 129.7 | 2.70 s | 12.14 s (1,612) | — |
| TP4, rounds 16 | 10.77 s (1,811) | 128.3 | 2.69 s | 12.33 s (1,588) | — |
| 2TP+2PP, MTP1 | 7.88 s (2,475) | 115.8 | 2.93 s | 12.76 s (1,534) | 26.9 s (2,388) |
| 2TP+2PP 24,16, MTP1 | 7.77 s (2,512) | 116.5 | 2.90 s | 12.56 s (1,559) | 27.5 s (2,336) |
| 2TP+2PP 28,12, MTP1 | 8.31 s (2,348) | 116.2 | 2.96 s | 12.65 s (1,547) | 29.1 s (2,208) |
| 1TP+4PP 10,10,10,10, MTP1 | 15.10 s (1,292) | 95.5 | 3.71 s | 16.97 s (1,154) | 49.5 s (1,298) |

The scheduling knobs are at their optimum, so leave them alone. A 2,048-token chunk costs about 5%
of cold prefill and 4% of the four-lane prefill wall, `--prefill-chunk 8192` is clamped back to
4,096 (the log still says "prompt chunks of 4096 tokens"), and `--decode-rounds-per-prefill` 4 and
16 land inside the run-to-run spread of a single 2.7-second batch. What the four-lane wall is made
of is four prompts going through one prefill path: their time to first token is where they queue —
8.8, 21.9, 28.7 and 35.4 s on TP4 for four 16K prompts, against 6.8, 16.2, 21.6 and 26.9 s on the
mesh. At 4.9K tokens a prompt the two topologies are level, because queueing and warm-up dominate.

`--prefill-stall-budget-ms`, which the launcher keeps commented out, is not on the table for this
family at all: the engine refuses it for Qwen4Exp — "sizes its own prefill steps;
--prefill-stall-budget-ms applies to Qwen3.5-family models". The sharing knob that does apply is
`--prefill-fold-hold-ms N`, which lets a prompt's last chunk wait up to N ms so a queued request can
join the same pass ([shared prefill pieces](../maintainer/shared-prefill-pieces-design.md)). On
2TP+2PP with MTP1 it is a wash at 25 and 150 ms. The mixed four-way batch holds 2.91-2.93 s in all
three arms; its first tokens go from 167, 228, 399 and 751 ms with the hold off to 182, 228, 419 and
606 ms at 150 ms — the last lane 19% earlier — and to 167, 351, 521 and 751 ms at 25 ms, where the
middle lanes are later for no gain. Four concurrent 4.9K prefills get a little *worse*: 12.62-12.66 s
with first tokens at 2.84, 5.94, 11.42 and 12.24 s, against 12.76 s and 2.98, 4.68, 9.36 and 10.18 s
unheld. The reason is in `execution::shared_pass_chunks()`: a pass is two chunks wide only with the
staged-batch probe on, the model dealt across devices, **and** the exchange cut into pieces, and
pieces lose on these cards — so a pass is one 4,096-row chunk here, and the window the hold waits
for only opens when a queued prompt fits the rows the current chunk leaves. Long prompts leave few.
Leave the hold at 0 and the rounds at 8; both arms answered with the same bytes as the unheld one.

The stage split is flat around the middle: 24,16 buys 1.5% of one long prompt and gives back 2.3%
of four concurrent ones, 28,12 loses both, and a pure four-stage pipeline (no tensor parallelism at
all) is last at everything — 1,292 tok/s of cold prefill, 95.5 tok/s decoded on one stream, 3.71 s
for the mixed four-way batch — because every rank computes whole rows for its ten layers and each
token walks four ranks in turn. It does leave 6.05 GiB free, the most of any configuration here.
`--stage-layers 20,20` stays the mesh default.

That closes the prefill question for this box, and it says prompt spans are the wrong thing to
build next under tensor parallelism. Cold 16K prompts cost the machine 9.1 s each on TP4 however
they arrive: two together finish at 9.1 and 18.1 s, four at 8.8, 21.9, 28.7 and 35.4 s, and the
aggregate is 1,810 to 1,814 tok/s at one lane or four. A span cannot raise a rate that is already
flat in concurrency; the layer-major spans that [Performance measures](../performance.md#prompt-spans-with-device-experts)
reports as a 2.0-2.2× first-token win had a different starting point — 256-token chats, where a
span of eight prompts reaches 2,048 rows to an expert call and one prompt alone reaches 256. Here a
chunk is already 4,096 rows with the experts resident, so an expert's weights are read over 4,096
tokens before the call ends. What spans would buy is queue fairness for the lanes behind the first,
and the two-stage mesh already buys more of that (its four lanes see 6.8, 16.2, 21.6 and 26.9 s
against TP4's 8.8, 21.9, 28.7 and 35.4 s) on top of 32% more prefill throughput. The planes a span
needs are also the part that cannot be shared today: they are sized per rank from the rank's own
row split, and the segment schedule puts rank 0 alone ahead of the layers.

One caveat about these walls: they are cold-prefill numbers. The same 16K prompt a second time reuses
its cached prefix and returns its first token in 0.0 to 0.1 s, so a four-lane load of shared
documents looks nothing like the tables above.

The topology decides which half of a request gets faster. Pipeline overlap across two stages gives
the mesh +36% on one long prompt and +32% on four concurrent 16K prefills (2,388 against
1,810 tok/s aggregate, and every lane's first token earlier), while TP4 keeps +11% decode on one
stream (128.5 against 115.8 tok/s) and a 5% shorter four-way mixed batch, and 3.1 GiB less free
memory to spend on KV. `PROFILE=balanced` stays the default for chat traffic; `PROFILE=mesh-mtp`
is the arm for four lanes that each bring a long document.

That arm had one defect of its own behind it, which this benchmark walked into. The context cache
saves a sequence image when a lane's prefix has to leave the device, and `save_image()` decided
whether a snapshot "holds no state" by requiring exactly two MTP buffers. A pipeline's leader stage
holds one MTP buffer pair per tensor-parallel rank, so on 2TP+2PP the check failed: the first
four-way batch after a long prompt returned `HTTP 500` — `qwen4_exp image: the snapshot holds no
state`, on the same lane each time — and those requests were lost. `save_image()` now compares
against `2 * mtp_rank_count()`, the way `copy_mtp()` and `size_snapshot()` already did, and
`check_images` runs with drafts enabled as well as without, so `ninfer_qwen4_exp_generate_real`
qualifies an MTP image save on a mesh (66.59 MB against 66.38 MB with drafts off) instead of the
first user who evicts a lane. Mesh spec-none never hit it, which is why the profile that ships
looked clean.

Capacity at four lanes on TP4 with rk4v4 and one device state slot: 131,072 per request leaves
1.86 GiB free; 196,608 fits with 531.6 MiB free and answers a 182,768-token needle correctly at
1,645 tok/s of cold prefill; 262,144 does not start (`cudaErrorMemoryAllocation` during startup,
even with `--kv-headroom-mib 2048`). The mesh has room to go further — 4.96 GiB free at the same
131,072 — and reaches 512K per request, above.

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

### What each profile defaults to

Long context is the point of this instance, so every launcher profile now defaults to the longest
context it can hold steadily, and "steadily" is a measured bar rather than a taste: a normal profile
takes the highest rung that starts and still reports **at least 1 GiB free** at startup; a `-long`
profile takes the highest rung that also completed a real request at that length, with **at least
512 MiB free**. `--kv-headroom-mib 4096` stays where it is, because the rungs below show that the
shortfall is never the reserve. Both artifacts measure the same footprint on the constrained card
(within 5 MiB at every rung checked), so one set of numbers serves both launchers.

| Profile | Shape | `--max-context` | Free at startup | Next rung up |
|---|---|---:|---:|---|
| `balanced` | TP4, 4 lanes, MTP1 | 163,840 | 1.19 GiB | 196,608 leaves 531.6 MiB |
| `long` | TP4, 2 lanes, MTP3 adaptive | 262,144 | 1.58 GiB | 327,680 leaves 715.6 MiB |
| `throughput` | TP4, 8 lanes, spec-none | 98,304 | 1.83 GiB | 131,072 leaves 853.6 MiB |
| `mesh` | 2TP+2PP, 4 lanes, spec-none | 458,752 | 1.33 GiB | 524,288 leaves 619.6 MiB |
| `mesh-mtp` | 2TP+2PP, 4 lanes, MTP1 | 458,752 | 1.31 GiB | 491,520 does not start |
| `mesh-long` | 2TP+2PP, 4 lanes, spec-none | 524,288 | 619.6 MiB | verified: the 450,067-token needle above |
| `single` | 1PP×4 stages, 1 lane, INT8 KV, MTP7 adaptive | 851,968 | 1.91 GiB | 1,048,576 leaves 749.6 MiB |

The bar is read off the line the engine prints at startup, which understates steady use by about
1.1 GiB: the media cache behind `--vision` (1.00 GiB) and the graph pools arrive after it. At the
458,752 rung the tightest card then holds **196 MiB free**, and holds exactly that through seven
minutes of 429,413-, 284,268- and 203,068-token requests plus four concurrent 99,492-token lanes and
a mixed batch — 84 samples, never lower, 0 errors — so the floor is flat rather than creeping. An
operator who wants a full GiB spare at runtime takes 393,216 (2.07 GiB at startup); one who wants
512K with drafts at four lanes either runs three lanes or looks first at `--vision`, whose cache is
most of the 1.1 GiB that separates 448K from 512K here.

The `single` profile was written for one card and is really a four-stage pipeline here, which is why
it reaches 832K where the four-lane shapes stop at 448K: one lane pays for 40 layers of state once,
not four times. Rungs are cheap to probe but not free — each one costs a ~3-minute cold start — and
a rung that fails, fails at `cudaErrorMemoryAllocation` inside `decode_graph.cpp` a few seconds
after `weights ready`, with no capacity line at all. That is what 491,520 does on `mesh-mtp`, with
either artifact.

Four lanes at the `mesh-mtp` default were then asked for four long documents at once: four
distinct 99,492-token prompts finished in 160.6 s (2,477.6 tok/s aggregate — 37% faster than TP4's
four 16K lanes per token) with first tokens at 52.9, 99.6, 132.2 and 158.8 s. Their 16-token
answers decode at 5.8 tok/s on three of the four lanes, because those lanes are generating while
another lane is still prefilled: with `--concurrent-prefill` on, a queued 100K-token prefill is not
interrupted for a request that wants sixteen tokens. A mixed batch sent after the long load returned
the usual 57.4-87.1 tok/s with the same response hashes as every other mesh arm, at 0 errors, so
this is scheduling, not state damage. Operators who would rather pay first-token latency for steady
decode should lower `--decode-rounds-per-prefill` (measured flat on short loads, but it is the knob
that starves a prefill instead of a decode) or keep one lane short.

With `--spec mtp` that ladder moves down a rung, and not only by the weights: the MTP block bound
for each tensor-parallel rank of the leader stage adds 1.1 GiB (27.7 against 26.6 GiB loaded), and a
verifying pass is two rows wide, so everything the runtime sizes from `--max-context` sizes twice.
The same four lanes with drafts on start at 384K with 2.07 GiB free and at 448K with 1.31 GiB free,
and refuse to start at 512K — `cudaErrorMemoryAllocation` inside runtime initialization, which
`--kv-headroom-mib 2048` and `1024` do not cure, so the reserve is not where the shortfall is.
512K with drafts therefore wants three lanes: 1,572,864 tokens and 1.64 GiB free, which keeps the
context and the drafts by giving up the fourth request. 448K over four lanes works with drafts on —
a cold 429,413-token needle answered `493817` after 3 m 09.7 s (2,270 tok/s of prefill, zero tokens
reused), decoded at 90.2 tok/s under MTP1, and the same prompt answered from its cached prefix in
0.21 s afterwards. Re-measured with the committed binary, spec-none at 512K reports 619.6 MiB free,
so the table above stands.

Cold 16K prefill A/Bs kept the existing 4,096-token chunk and INT8 prompt partials: 4,096 tokens
5.783 s, 2,048 tokens 5.753 s (only 0.5%, not significant), 1,024 tokens 6.416 s, and BF16 partials
5.891 s. Packed prompt spans are still disabled under tensor parallelism because their planes and
layer-major execution need TP-aware allocation; do not enable that path as a context or prefill
shortcut.

## Launch

`PROFILE=mesh /public/llm/ninfer-qwen4-35b-a3b.sh` selects 448K, four concurrent requests, rk4v4,
one device checkpoint slot and `--stage-layers 20,20 --spec none`. The API key and port remain
configurable as before. `PROFILE=mesh-mtp` selects the same 448K mesh with MTP1: it answers what
spec-none answers and is 32% faster at four concurrent long prefills, at 11% slower single-stream
decode. `PROFILE=mesh-long` is the one rung higher — 512K at four lanes, spec-none, 619.6 MiB free —
and 512K with drafts means `--max-concurrency 3` (1,572,864 tokens, 1.64 GiB free). Every profile now
defaults to the longest context that clears the bar above: `balanced` 163,840, `long` 262,144,
`throughput` 98,304, `mesh` and `mesh-mtp` 458,752, `mesh-long` 524,288, `single` 851,968.
From 2026-12-06 the four-card instance runs `mesh-mtp`: 2TP+2PP with MTP1 at 448K per request and
four lanes, verified cold at 429,413 tokens (2,272 tok/s, 189 s to first token, `493817` correct,
90.2 tok/s decoded under MTP1, 0.21 s from the cache on a repeat).
