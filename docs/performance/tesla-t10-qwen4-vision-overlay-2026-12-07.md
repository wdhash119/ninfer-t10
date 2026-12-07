# Tesla T10 x4 / Qwen4-35B-A3B: Vision streaming and the round accounting (2026-12-07)

Four-card `2TP+2PP` mesh (`--stage-layers 20,20`), the uncensored UD-Q4_K_XL + Q8_0-engram
artifact, `rk4v4`, one device state slot, `--concurrent-prefill --decode-rounds-per-prefill 8`,
INT8 prompt and decode partials, device experts, disk n-gram, CUDA 13.4, the worktree build of
`bff9356c4`. Raw rows, driver scripts and the nsys traces are under
`profiles/bench/qwen4-opt-20261207/` (local).

## Streaming the Vision tower buys 1.62 GiB on the constrained card

`--vision` keeps the tower on every card. `--vision-residency overlay` keeps it in host memory and
borrows device memory per image, and on this model and card it costs nothing measurable:

| Configuration | Startup free | Device 0 weights / workspace | One image request | Image answer |
|---|---:|---|---|---|
| 512K, four lanes, tower resident (before) | 619.6 MiB | 6.82 / 3.72 GiB | 1.46 s for 45 tokens | `NIFER VISION 731；three red circles；left` |
| 512K, four lanes, `--vision-residency overlay` | **2.24 GiB** | 5.99 / 2.92 GiB | 1.50 s for 45 tokens | the same bytes |
| 576K (`--max-context 589824`), four lanes, overlay | 1.45 GiB | 5.99 / 3.17 GiB | 1.50 s | the same bytes |
| 640K (`--max-context 655360`), four lanes, overlay | does not start (runtime init) | | | |

The freed 1.62 GiB is the tower's device copy plus the workspace its resident pass needed. Prefill
and decode rates are unchanged by the switch (16,342-token cold prefill 2.43k tok/s and single-stream
decode 79.3-84.2 tok/s with and without it, five and one runs agreeing within 0.3%).

What the switch buys, and its limit:

* the shipping `mesh-long` rung (512K, four lanes) now starts with **2.24 GiB free instead of
  619.6 MiB**, which is the difference between a configuration that can absorb a lane eviction and
  one that cannot;
* it makes **576K over four lanes reachable** (2,359,296 KV tokens, +12.5% per request over the old
  ceiling), which is offered as `PROFILE=mesh-max`;
* at that rung, four concurrent 65K prefills plus an image request took the constrained card to
  **112 MiB free** (60 samples at 2 s, zero errors, every request answered) - under the box's own
  512 MiB steady bar for a `-long` profile, so 576K stays an optional arm rather than the default;
* `--media-cache-mib 0` changes nothing (112 MiB again): the prepared-media cache is host memory, so
  it cannot be traded for KV, and `--gdn-state-fp16` leaves the capacity line exactly where it was
  (1.45 GiB at 576K, state 4.54 GiB per card) because it halves the **host** state images - neither
  knob buys context; with the tower streamed, 640K over four lanes does not start under any of them;
* 512K with `--spec mtp --draft-tokens 1` still does not start even with the tower streamed - the
  MTP block's 1.1 GiB of per-rank weights and the doubled `--max-context`-sized workspaces are
  larger than what streaming frees. 512K with drafts still means three lanes.

## Where a prefill chunk and a decode round actually go

`nsys` collected from process start, split into phase clusters, per device
(`analyze_nsys.py`). 16K cold prefill, one lane, `2TP+2PP`:

| Share of that card's busy time | Kernel | Launches |
|---|---|---:|
| 24% | `magma_sgemmEx_kernel<float, bf16, float>` - the SM75 cuBLAS path with no tensor cores | 650 |
| 12% | `sparse_attention_tc_kernel<8, rk4v4>` (22 ms each) | 25 |
| 20% | `moe_mul_mat_q<q4_k/q5_k/q6_k,128>` (the routed experts' prefill products) | 368 |
| 13% | Gated DeltaNet chunked: `state_passing` + `prepare_wy_wu` + `output` | 225 |
| 7% | `mul_mat_q<q8_0,128>` (dense projections) | 360 |
| rest | hyper-connection `hc_mix`/`hc_norm`, `combine_fixed`, exchanges | |

Each card is busy for 4.4 s of the 7.3 s the chunk takes (57-62%). Removing the cuBLAS route
(`--prefill-cublas` off) moves **no wall-clock number at all**: 16K cold prefill 2.43-2.44k tok/s,
62K cold prefill 2.66-2.67k tok/s, decode 79.3-79.6 tok/s with the flag and without it, in five
arms. The bf16 GEMM is 24% of a busy time that already has 40% slack, so cutting it buys nothing
while the pass is scheduled the way it is - the same lesson the 27B line learned twice
([P1-1A](tesla-t10-optimization-plan-2026-11-27.md)), now with the wall-clock A/B to prove it here.

Decode, four lanes, one round:

| Card | Busy per round | Launches per round | Round |
|---|---:|---:|---:|
| 0 (stage 0) | 11.6 ms | 926 | |
| 1 (stage 0) | 11.9 ms | 947 | |
| 2 (stage 1) | 12.1 ms | 927 | 20.8 ms |
| 3 (stage 1) | 12.2 ms | 925 | |

Four cards spend 47.8 card-ms per 20.8 ms round: **about two cards' worth of the four are working at
any instant**, because every round walks stage 0 (TP pair) and then stage 1 (TP pair) for the whole
batch. The kernels themselves are near the byte limits for their shapes - the experts'
`moe_decode_up_kernel<q4_k,4>` reads its 18.9 MB per layer per card in 52 us (363 GB/s against the
measured 375 GB/s ceiling), the split head's `magma_sgemmEx` 207 MB in 390 us - so the round's extra
9 ms is waiting, not work.

`--no-cuda-graph` costs nothing at four lanes (43.0-51.4 tok/s per lane against 43.5-51.3) and
**gains 6.2% at one lane** (84.3 against 79.4 tok/s), which says the graph replay, not host
submission, is what costs at low lane counts. Not promoted: the four-lane KPI is flat and graphs cut
host load several-fold.

## Concurrency: what is and is not flat

| Workload | One lane | Four lanes | Aggregate |
|---|---:|---:|---:|
| Cold 16K prefill | 2,430 tok/s | TTFT 6.8 / 14.1 / 19.1 s (three cold + one cached) | 2,385 tok/s |
| Cold 65K prefill | 2,670 tok/s | TTFT 24.7 / 30.3 / 54.9 / 73.7 s | 2,792 tok/s of computed tokens |
| Decode | 79.4 tok/s | 43.5-51.3 tok/s per lane | 155-192 tok/s (ramp-dependent; 192 steady with the burst harness) |

Prefill aggregate is flat in concurrency (+4.6% at four lanes on 65K prompts, within the +-8%
cadence scatter), so lane N's first token arrives after N single-prompt times. TP4 is worse at both:
1.93k tok/s of cold 16K prefill, and 17.8-19.1 tok/s per lane decoded at four lanes against the
mesh's 43.5-51.3.

That flatness is the shape of the pipeline, not a kernel limit: a request's chunk goes stage 0 then
stage 1, and the next request's chunk waits for the whole pass. Two chunks in flight - stage 0 taking
chunk B while stage 1 finishes chunk A - is the same structural step as splitting a decode batch into
one group per stage. Its ceiling is measured by the numbers above: prefill 2,700 -> ~4,600 tok/s and
the four-lane round 20.8 -> ~12 ms (192 -> ~330 tok/s aggregate), and the memory it needs is a second
set of the per-rank activation planes (16.8 MB of hidden-2048 columns per 4,096-column chunk per
rank, plus the HC and MoE planes) - affordable at the 131K-262K rungs, not at 512K. The planes are
single-buffered today (`Executor::Impl::rank.*` sized `prefill_chunk`), and one `forward()` call runs
both stages, so this is executor work, not a scheduler flag: `--prefill-fold-hold-ms` and
`--decode-rounds-per-prefill` were measured on this family already and are flat.

## What to run

`PROFILE=mesh-long` (the instance's current shape) is 512K, four lanes, `2TP+2PP`, spec-none, with
`--vision-residency overlay`: 2,097,152 KV tokens, 2.24 GiB free at startup, verified serving and
answering an image request after the change. `PROFILE=mesh-max` is the 576K arm described above.
Rollback for both launchers is the `.bak-20261207-pre-vision-overlay` copy of the same script.
