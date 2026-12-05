# Qwen4-35B-A3B 2TP+2PP on 4×Tesla T10（2026-12-06）

## Interface

`--tensor-parallel --devices 0,1,2,3 --stage-layers 20,20 --spec none` creates two stages of 20
layers, with TP ranks 0/1 and 2/3. Equal group sizes and equal local tensor-split proportions are
required. The existing TP4 (no stage layers) and PP4 (no TP) paths remain separate.

This version deliberately requires `--spec none`. MTP, DFlash2, DSpine, latent MoE and dense Qwen4
are rejected for TP+PP until their own drafter/state contracts are implemented.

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

The real model initially exposed and these tests now cover: Binder full-object/shard conflicts,
stream ownership, local-vs-global rank events, stage-specific MoE tables, GDN/QSA scratch, snapshot
layout, head link direction and CUDA graph leader streams.

## Correctness

The real UD-Q4_K_XL engine test (`ninfer_qwen4_exp_engine_real`, four devices, stage layers 20,20)
completed prefill and eight-token generation without CUDA or host errors. TP4 and PP4 controls were
also run. TP groups may change reduction order, so the test keeps the existing first-token check
rather than requiring later greedy tokens to match PP byte for byte.

A serving request with Vision, rk4v4, cuBLAS, INT8 prompt/decode partials and a 4,096-token prefill
chunk produced a coherent Chinese answer and stopped normally. The same serving configuration with
`--spec mtp` is intentionally refused at startup.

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

## Launch

`PROFILE=mesh /public/llm/ninfer-qwen4-35b-a3b.sh` selects 131K, four concurrent requests,
rk4v4, one device checkpoint slot and `--stage-layers 20,20 --spec none`. The API key and port
remain configurable as before.
