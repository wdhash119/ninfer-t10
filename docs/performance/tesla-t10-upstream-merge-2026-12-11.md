# Tesla T10: upstream merge of 2026-12-11 (69 commits), and the line moved under it

Host: `wsdev` (4× Tesla T10, TU102GL, `sm_75`, 56 SM, 4 MiB L2, 16 GiB, PCIe Gen3, no NVLink),
CUDA 13.4 / NVCC 13.4.92, `-DCMAKE_CUDA_ARCHITECTURES=75`, Release, tree `/public/src/ninfer-t10`.

* **Control**: the binary the line was running, build
  `2026-12-08.1+2026-12-08.1-114-gb573e767d` — `feat/ninfer-v4-opt` (`21b9a0fe` NInfer v4 artifact
  format, `a6af83c5` modular overlays and the TP+PP MTP fix, `f5c28d32` tiered PLE and SM75 FP16
  linear, `b573e767d` the v4 interop tests), which the operator started on Dec 9 23:26 on the
  rewritten launcher's default tier. It is kept as `build/ninfer-serve.premerge`, and it is an
  ancestor of the pre-merge master, so the merge drops none of that work. **Its startup block was
  never captured** — the service ran attached to a terminal (`/proc/<pid>/fd/1` → `/dev/pts/3`),
  not to a log — so this report has no control column for start-up and capacity.
* **Treatment**: `4a3a6b0d6` — this tree after merging 69 upstream commits, upstream
  `2026-12-08.1` (`758baa4a9`) → `0d4225d0d`, which carries the tags `2026-12-08.2`, `2026-12-08.3`,
  `2026-12-09.1` and `2026-12-10.1`; upstream's own range is 256 files, +8,409/−1,535, and the merge
  against this fork's tree is 255 files, +8,403/−1,536. Build
  `2026-12-10.1+2026-12-10.1-116-g4a3a6b0d6`.
* **The tier moved too, and it is not this merge's doing.** Since the 2026-12-07 report the launcher
  was rewritten: `/public/llm/ninfer-qwen4-35b-a3b-uncensored-q4.sh` (`mesh` / `mesh-long` /
  `mesh-max` / `mesh-1m`) is gone, and `/public/llm/ninfer-qwen4-35b-a3b.sh` ships three tiers —
  `fast` (4TP, 256K, int8 KV, MTP3), `balanced` (**default**: 2TP+2PP `21,19`, 512K a lane, `rk8v4`,
  bf16 partials, spec-none) and `long` (2TP+2PP `21,19`, 1M a lane, `rk4v4`, `--kv-resident 32768`,
  int8 partials). Production runs `balanced`. Everything below that is not a route-catalog statement
  therefore describes a **different tier** than the 2026-12-07 report's table, and the two tables are
  not comparable row by row.

## What conflicted

Twelve files, all resolved by keeping both sides' intent.

* `README.md` — the fork's README is kept whole, as in every previous merge.
* `src/models/qwen4_exp/executor.cpp` — nine hunks, and the interesting ones are all the same
  collision: upstream generalised the executor for a flat TP layout while this fork's executor
  addresses **pipeline stages** and converts a stage to its TP group leader at bind time
  (`leader = tensor() ? group_begin(segment.rank) : segment.rank`).
  * upstream gave `PassGraphs` a `segment_plan` span (`bind_segments(shape, plan, parts, t)`, stored
    as `shape.segment_plan`) and a second, shorter segment list `short_verify_segments` for one
    Blackwell device with host experts. Both are taken, and the fork's stage→rank conversion is
    applied to `plan` everywhere the fork had applied it to `segments` — the graph teardown loop, the
    decode/verify step loop, its `cross_group` calls and its pipelined-slot boundary events. Keeping
    the fork's list where upstream reads `plan` would have replayed graph `i` on the rank of
    segment `i` of a **different** plan.
  * `run_divided_mtp_head` grew upstream's ID-only draft exchange (`ids`, `sampled_step`,
    `select_keys`, `argmax_merge_shards`, `sample_draft_shards`). It keeps the fork's group-local
    mesh — `base = head_group_begin()`, `lead = model.head_rank() - base`, links at
    `head_links[base + r]` — with upstream's `0` becoming `lead` and `head_links[r - 1]` becoming
    `head_links[base + r]->`.
  * `model.head_rank()` means two things in this tree: upstream's is the last **stage index**, this
    fork's is the physical leader of that stage's group (`(stages − 1) × tensor_group_size()`), with
    `head_stage()` added for the old meaning. Upstream's new call sites sit in code that assumes
    rank == stage, so each one was read and kept as the fork's form: the segment planner keeps
    `head_stage()`, the workspace sizing keeps `rank == head_rank`, and the shard count in the
    draft-key term becomes `parts()` (the group) rather than `device.size()` (the machine).
  * upstream's new `head_links.emplace_back(device, r, 0, …)` in `allocate_exchange` would have
    doubled links this fork already builds per physical rank; only its **sizing** is taken — the
    DFlash2 candidate bytes, `max(head_rows × head_columns × 2, dflash2_head_columns ×
    kDFlashCandidates × 8)` — into the links the fork builds, and its `mtp || dflash2_head_columns`
    gate onto the fork's draft-link loop.
* `src/models/qwen4_exp/model.cpp` — the fork guards every draft head use on the artifact actually
  declaring it (`dir_uses.contains({"text/output_head", "mtp/final_hidden"})`), because under TP+PP a
  stage binds none of what another stage projects; upstream added the DFlash2 use unconditionally and
  the rule that a `--proposal` drafter does not ask for `dflash2/final_hidden`. The guard is kept and
  upstream's rule is folded into it.
* `src/calibration/route_catalog.cpp` — upstream renamed the block gate `!volta` → `!pre_turing` for
  Pascal; the fork's MXFP8 prefill keys live inside that block behind `!turing_shapes`. Upstream's
  gate, the fork's keys.
* `src/calibration/device_calibration.cu` — both sides added a whole function at the same place: the
  fork's `calibrate_gguf_mxfp8` and upstream's `calibrate_gguf_projection` (the new
  `gguf_projection/*` keys). Both are kept; the merged file's calibration entry point already calls
  both.
* `src/ops/linear/gguf/gguf_linear.cpp` — the fork plans the plane, fixup, MXFP8 and FP4 scratch
  **lazily** (this card has ~1.8 GiB to spare, and an unconditional plane is what used to eat it);
  upstream kept the unconditional allocation and renamed `fixup_bound()` to
  `gguf::matrix_fixup_capacity_bytes()`. The fork's plan is kept and renamed, in both places the fork
  still called the old name — the second one sat outside the conflict and would not have compiled.
* `src/core/tensor_parallel.cu` — the fork guarded the flag-wait pause with
  `#if __CUDA_ARCH__ >= 700`; upstream replaced it with `core::device_poll_pause(200)`, which does
  that and, below `sm_70`, spins on `%globaltimer` instead of not pausing at all. Upstream's call is
  strictly better for Pascal and identical here.
* `src/ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_plan.cpp` — upstream's
  `columns <= (current_device_pascal() ? 80 : 88)` over the fork's named `projected` local, which the
  workspace-capacity function reads.
* `src/serve/http_server.cpp` — includes: the fork's KVMem monitor and OpenAI-chat paths plus
  upstream's `serve/systemone_transport.h`.
* `tests/ops/linear/test_gguf.cpp` — two new test functions at the same place: the fork's
  `cross_device_matrix` (the same encoded matrix on two cards, for attributing cross-card greedy
  drift) and upstream's `q8_projection_rows`. Both are kept, and the fork's call is moved to
  upstream's four-argument `matrix_fixup_bytes(type, rows, columns, k)`.
* `cmake/Dependencies.cmake` — upstream's two-line `NINFER_CUBLAS_TARGET` forms: the fork's local
  `ninfer_cublas` interface target is not consumed in those branches, every consumer takes the
  variable directly.
* `docs/cli.md` — the fork's `--mtp-attention-window` / `--lookup-ngram` rows carry the KVMem
  sentences (`refused with --kvmem`, and KVMem drafting copies with `--ngram-draft-tokens`);
  upstream's row adds Gemma 4 26B-A4B to the automatic-MTP pair. Upstream's text with the fork's
  KVMem clauses.

### Two merges that conflicted only at compile time

Both of these merged cleanly and were caught by the compiler, not by a marker. They are the reason
this report exists next to the commit message.

* **`executor.cpp`, upstream's new head-link users.** upstream writes `head_links[r - 1].send(...)`
  and `std::all_of(head_links.begin(), head_links.end(), [](const StageLink& link){…})` against a
  `std::vector<StageLink>`; here `head_links` is a `std::vector<std::unique_ptr<StageLink>>` indexed
  by **physical** rank, with nulls on the ranks outside the head's group. The DFlash2 shard merge now
  addresses `head_links[r]->`, and the `ids_only` probe — "can every link carry this shortlist" —
  skips the nulls, which is exactly the set of links that carry nothing.
* **`src/serve/openai_responses_response.cpp`.** upstream added a display-only reasoning summary: a
  `kReasoningSummaryPlaceholder` string, a `reasoning_summary(request)` helper, and four
  `response.reasoning_summary_*` SSE events. The fork had deleted the helper and answers a summary
  request with the **raw reasoning** and an empty summary. git kept upstream's helper *and* the
  fork's `response_common`, which no longer wants it, so the file stopped compiling at the streaming
  path. The fork's reading wins — `tests/test_openai_responses.cpp` asserts
  *"unsupported summaries must not emit summary events"* and *"reasoning output_item.done preserves
  raw text with an empty summary"* — so upstream's helper, its constant and its four events go, and
  both Responses suites pass against the rebuilt binary.

## What the batch brings to a Turing card — and what it does not

* **A new build tier this machine is not in**: Pascal `sm_60`/`sm_61` (#721-#724, #679's portable
  route headers) — its own SIMT linear, causal attention with `ggml_fattn_pascal.cuh`, GGUF
  FlashAttention, the 48 KiB shared-memory guards, GTX 1080 Ti and Tesla P40 profiles, and CUDA 12.9
  packaging. What it cost here is most of the conflicts above, because the Pascal work renamed the
  pre-Turing gate and generalised the executor for flat TP. What it gave here is
  `core::device_poll_pause`.
* **`sm_89` optimization work (#679, `spk-c`)** — packed sparse KV decode, fused HC injection,
  format probes, shape-specific GGUF MMQ tiles, a zero-workspace tensor-unlock GEMM, and six docs.
  It arrives with strict opt-in guards and is a Turing-adjacent card's line; nothing here enables it,
  and none of it is measured.
* **Drafting over vocabulary shards (#709)** — `perf(mtp): select draft tokens on vocabulary shards`
  and `perf(dflash2): merge proposal candidates across vocabulary shards` are the ID-only exchange
  merged above: instead of streaming whole logits shards through the head link, each rank sends
  ordered keys (one per column greedy, up to the sampler's top-k cap for a draw) and the leader
  merges. On a TP head that is a large drop in link bytes. `balanced` ships `--spec none`, so this
  line takes the code and not the win — it is the path to re-measure if MTP or DFlash2 comes back.
* **Reachable and unmeasured**: `fix: keep Qwen image grids within the merged-token limit` (#716) and
  `fix(qwen4_exp): forward vision_max_merged_tokens and media_preprocess_threads to frontend` (#706)
  both sit in front of the Vision overlay this line runs with `--vision-residency overlay`;
  `fix(jev): accept compressed System One requests` (#652) and `fix(systemone): accept scores with
  one level` (#729) are serve-side request handling, next to the fork's KVMem metrics in
  `http_server.cpp`.
* **Not this machine**: WDDM host-image pinning (#725, Windows); NVFP4 tensor-core reduction order
  (#718, `sm_120a`); the Q8 shared-expert activation reuse across verification rows (#710) and the
  host-expert verification graph (#726) both need `--expert-residency host` and a spec round, which
  this tier does not run; the Hy4 cached-expert sum (#717) and Gemma 4 assistant floor (#712) are
  other families; the CI routing, portable route headers and packaging work (#713, #715, #708) is
  what the fork builds from source anyway.

## The catalog moved: 144 keys, and 12 of them are for another class of card

`d6798926b` (`perf(profiles): the A40's gguf_projection route keys`, #735) added the
`gguf_projection/*` family, and the pre-Turing work added the two `moe_route/bf16/*` keys. The
Turing-tier key set went 132 → 144 and the digest moved:

```
WARN engine | …/device-profiles.json: the entry for nvidia-tesla-t10-sm75 was calibrated against
route catalog 233549f6dff80811 (build 2026-12-07.2-107-ga90590722), this build's is
be91e7e60c67d763; it is ignored. Recalibrate (ninfer-calibrate, or --device-profile calibrate)
```

The 12 additions, all of them in the 2048- or 2560-wide hidden class the A40 profile describes:

```
gguf_projection/q5_k/12288x2048   gguf_projection/q8_0/{256x2048, 512x2048, 1024x2048,
    2048x2048, 2048x4096, 2048x6144, 2048x10240, 6144x2048}
moe_route/bf16/2048   moe_route/bf16/2560   q6_head/248320x2048
```

This artifact is 5120-wide, so **none of the 12 keys is ever consulted by a call this line makes** —
the cost is calibration time, not a changed schedule. Measured on idle cards (production stopped,
`nvidia-smi --query-compute-apps` empty):

```
calibration: 144 keys measured, 98 routed off the compiled route in 250.0 s
stored 144 measured keys for nvidia-tesla-t10-sm75 (56 SMs, route catalog be91e7e60c67d763)
```

Against the previous entry (`profiles/bench/t10-upstream-merge-20261211/device-profiles.{pre-merge-132-keys-233549f6dff80811,post-merge}.json`),
over the 132 keys the two entries share:

* **37 keys changed their band table, 60 band values in all.**
* **44 of the 60 are `gguf_moe_columns/*`** — the routed-expert vector products, per format, per
  spread-or-whole row form. That is where this batch's GGUF MoE decode work lands: upstream's
  `perf(moe): even-share and grouped decode kernels for the other GGUF MoE families` (in this
  batch, through #706) and the fork's own `78d10608` (`perf(moe_experts): GGUF decode down rows in
  even shares, IQ4 in code order`), which the v4-opt control line already carried, both change what
  those keys are deciding between. The rest spread over `attn_i8_small` (7), `q8_ksplit` (4),
  `gdn_two_stage` (2), `gguf_moe_vector` (2) and `t2_i8_small` (1).
* **One of the 60 sits at a band of 1,048,576 tokens or above**: `attn_i8_small/h24/rk4v4-e8/w1`
  swaps `4x2x32e` for `8x2x32e` at 1 M. This tier stores `rk8v4`, so that band is not even on the
  format this line runs.
* Read that with the honest caveat: the entry is a **re-measurement**, so part of the movement is
  this card's run-to-run timing spread and not upstream code. The concentration in one family is
  what makes the GGUF MoE explanation the likely one for the bulk of it.

## Method

One window, scripted:
`profiles/bench/t10-upstream-merge-20261211/recalibrate_and_restart.sh` — on disk, not in git
(`profiles/` is git-ignored, `.gitignore:75`), so it survives for the next merge only as long as the
checkout does. Same five steps as the 2026-12-07 report — stop by the listener's argv, wait for the compute-apps list to go empty,
`build/apps/ninfer-calibrate --device 0`, restart through the launcher, prove a changed PID — and two
new traps:

* **The launcher takes no positional arguments any more.** The old invocation
  `bash <launcher> dummy` came from the previous script; the new one ends in
  `exec "$NINFER_BIN" "${PARAMS[@]}" "$@"`, so `dummy` reaches `ninfer-serve` as a stray positional
  and the server prints its usage and exits. The first restart after the calibration did exactly
  that, with `/health` answering 404 and no listener.
* **Production no longer logs to a file.** It ran on a tty, so there was no startup block to read and
  no `LOG_MARK` to diff. The restart now appends to `/public/llm/ninfer-qwen4-35b-a3b.log` and reads
  the new block by byte offset.

Downtime taken: **9 min 40 s** (stop 01:46:06 → listening 01:55:46), of which 251 s was the
calibration and ~4 min was the failed start and its diagnosis.

## Result

The merged build, `balanced` tier (`2TP+2PP 21,19`, 512K a lane, `rk8v4`, chunk 2048, spec-none),
start 01:55:46 (`profiles/bench/t10-upstream-merge-20261211/startup-recalibrated.log`):

| Line | Value |
|---|---|
| Build | `2026-12-10.1+2026-12-10.1-116-g4a3a6b0d6 (nvcc 13.4.92, 75)` |
| Route profile accepted | `device profile nvidia-tesla-t10-sm75: 144 routed keys (ninfer-calibrate on Tesla T10)`, four times, one per rank |
| `engine ready` | total 29.9 s, weights 25.8 GiB, `CUDA sync auto`, driver native Linux |
| Plan | 2 stages, prompt chunks of 2048 tokens, experts in device memory, n-gram table from the artifact, row cache 2047 MiB, state 21688 |
| `capacity` | KV 2,097,152 tokens, `rk8v4`, explicit · runtime 25.8 GiB · free 1.85 GiB |
| Per card (dev 0-3) | weights 6.23 / 6.25 / 6.84 / 6.46 GiB · state 5.30 / 5.30 / 5.29 / 5.29 GiB · workspace 1.80 GiB / 771.3 MiB / 1.27 GiB / 839.6 MiB |
| Context cache | host images 8.00 GiB, shared pages · disk tier off · prefix cache file off · slots 4 |
| Device memory after start | 14,041 / 12,987 / 14,099 / 13,237 MiB of 16,384 |
| Fixed greedy answer | `ORCHID=493817 COLOR=COBALT`, twice, identical (`niah-recalibrated.txt`) |

The 1.85 GiB of free memory is the number that decides whether the next feature fits, and it is
**the tier's**, not the merge's: `balanced` runs `rk8v4` at 512K a lane, where the 2026-12-07
report's `mesh-long` ran `rk4v4` at 768K. Do not read this row against that table.

## Tests

Only the Responses guard ran in the merge window itself:

* `ninfer_openai_responses_test` and `ninfer_openai_responses_store_test`, rebuilt against the fixed
  tree: **2/2 pass** in 0.18 s. These are the guard for the reasoning-summary resolution above, and
  they are CPU-only, so they cost nothing next to a loaded line.
* `cmake --build build --target ninfer_tests -j12` now succeeds (the operator's own build of that
  target had stopped at the GGUF MMQ objects it deleted and rebuilt).

The full sweep came later, in the idle window below: see [Tests, on idle cards](#tests-on-idle-cards).

## Not measured

* **No control start.** The control binary exists (`build/ninfer-serve.premerge`) but starting it
  would have needed the cards, another profile swap, and a second window; the table above therefore
  claims only what a single start can support. The idle window went to the gate and the test sweep
  instead, so the pre-merge build has still never been started in this window.
* Prefill and decode rates, lane behaviour, the Vision grid fixes, the Responses path beyond its unit
  tests, answer quality beyond the fixed prompt, every family but Qwen4-35B-A3B, and every
  architecture but `75`.

## Operations

* **What is live**: `/public/llm/ninfer-qwen4-35b-a3b.sh` with its default `PROFILE=balanced` on
  `:8123`, artifact `qwen4-35b-a3b-uncensored-ud-q4_k_xl-q8-engram.ninfer` (a v4 bundle), log
  `/public/llm/ninfer-qwen4-35b-a3b.log` (new: the service is detached, not on a tty), build line
  `2026-12-10.1+2026-12-10.1-116-g4a3a6b0d6`, argv in `profiles/bench/t10-upstream-merge-20261211/live-argv.txt`.
* **Rollback is two artifacts, not one.** A rollback to the pre-merge binary
  (`build/ninfer-serve.premerge`, `…-114-gb573e767d`) must also restore
  `profiles/bench/t10-upstream-merge-20261211/device-profiles.pre-merge-132-keys-233549f6dff80811.json`
  over `~/.cache/ninfer/device-profiles.json`: an entry is keyed to the route-catalog digest of the
  build that measured it, so the old binary would refuse `be91e7e60c67d763` and time routes inside
  every start (~4 min). The pairing is digest-correct but not proven equal to what the line ran on:
  the saved file records `calibration.ninfer_build = 2026-12-07.2-98-gf45c82cfd-dirty`, and
  `gf45c82cfd` is **not in master's history** — it is a KVMem-port worktree build — and its
  `q8_ksplit` values sit ~4% off the idle re-measurement later made at `-107-ga90590722`. The
  rollback would land on timings close to, but not identical to, the control line's.
* **Check the digest before spending a calibration**, the same one-start probe as ever
  (`build/apps/ninfer-serve /path/does-not-exist.ninfer --devices 0`, read the first lines for
  `device profile …` against `was calibrated against route catalog …; it is ignored`). It is the only
  way to tell "the entry stands" from "the entry is refused" without burning four idle cards for
  four minutes.
* **Build `ninfer-calibrate` in the same pass as `ninfer-serve`** — the stored entry's
  `calibration.ninfer_build` is what it says, and a stale calibrate app makes the profile's provenance
  line lie. The engine matches on `calibration.route_catalog` alone; the build field is for humans.
* Calibration itself: 250 s with four idle cards, `origin = ninfer-calibrate on Tesla T10`. Do not
  let the engine write the entry in-process while production loads the cards — it stores the timings
  it measured between other people's kernels (that is how the 2026-12-08 entry got contaminated, see
  [the opt report](tesla-t10-qwen4-opt-2026-12-08.md)).

## The line's first throughput gate: 88.7 / 141.0 / 237.6 tok/s

The merged line served two days without its own `serve_load` numbers, so it finally got them in an
idle window, against itself: production stopped, its own argv replayed on `:8094` with `--api-key`
dropped (the harness sends no `Authorization` header and cannot drive `:8123` —
the note `.memory/serve-load-cannot-drive-the-keyed-production-port.md`; and two TP4
instances of this artifact do not fit at once), then production restored. One script end to end:
`profiles/bench/t10-upstream-merge-20261211/gate_then_tests.sh`; rows in
`profiles/bench/t10-upstream-merge-20261211/chat.jsonl`, twin startup in
`…/gate-balanced-20261211/twin-startup.log` (same build, 144 keys, `total 29.8s`, `free 1.85 GiB`).

Warm with the `document` profile, 1,491 prompt tokens, no cache: TTFT p50 793.8 ms, aggregate
42.4 tok/s → **~1,879 tok/s prefill on one row**. Then `chat`, 256 tokens per client:

| clients | steady t/s | round t(N), ms | TTFT p50, ms | ITL p50, ms | aggregate t/s |
|---|---|---|---|---|---|
| 1 | 88.7 | 11.3 | 106.5 | 11.2 | 85.8 |
| 2 | 141.0 | 14.2 | 103.8 | 14.2 | 133.0 |
| 4 | 237.6 | 16.8 | **409.1** | 16.8 | 209.6 |

Against the gate this line replaced — 85.7 / 141.4 / 197.3 t/s at TTFT 95.3 / 111.4 / 111.5 ms and
ITL 11.3 / 13.8 / 19.2 ms, taken on the *previous* line (`512K / 20,20 / chunk 4096 / rk4v4`,
`5894379`, the note `.memory/t10-qwen4-launch-performance-gate.md`):

* **C4 decode is 20% faster** (237.6 against 197.3 aggregate) and the per-row round time at C4 is
  16.8 ms against 19.2 ms. That is what the `21,19` rebalance and the opt branch's 2-wave pipelined
  decode (245.95 t/s on `21,19` against 201.64 on `22,18`,
  [the opt report](tesla-t10-qwen4-opt-2026-12-08.md)) were for; rk8v4, whose KV reads are 1.33x
  wider than rk4v4, is the price paid for the context.
* **C4 first token is 3.7x slower** (409.1 against 111.5 ms). With four rows arriving together and
  chunks of 2,048 instead of 4,096, each row queues behind more prefill rounds. If anyone reports the
  line feeling slow to *start* an answer under load, look here first.
* C1 and C2 decode are unchanged within noise (88.7 against 85.7, 141.0 against 141.4): at two rows
  the pipeline is not the limit.

Not a clean A/B — stage split, KV format, chunk, topology and build all moved together — but it is the
line's own baseline, and from here deltas become attributable one variable at a time.

## Tests, on idle cards

`profiles/bench/t10-upstream-merge-20261211/ctest-idle.log`, run in that same window right after the
gate: **456 of 486 pass (94%)**. The suite grew from 409 on 2026-12-07 because the KVMem port and this
batch added programs. The 30 failures fall into five groups with different stories:

| group | count | what it is |
|---|---|---|
| harness programs that cannot run as registered | 15 | thirteen print their usage line and exit (`p4_*`, `memory_*`, `prompt_page_lse`, `migration_concurrency`, `active_kv_ssd`) — ctest starts them without the artifact argument they expect; `kvmem_checkpoint_pool_test` and `nvfp4_native_scale_test` report `unknown program '…'; --list shows them`: registered, not compiled into `ninfer_tests` |
| environment / arch | 4 | `chat_templates_test`: `No module named 'jinja2'`; `ssd_failure`: Windows-only fault injection (Linux coverage lives in `spill_io_test`); `tma_shared_card_test`: FP8 A8 needs sm_100a/sm_120a; `hy4_flash_cached_experts_real_test`: `Not Run` |
| fork-side KVMem / layerwise option validation | 5 | `kv_capacity_test` ("mixed accepted an invalid concurrency"), `serve_options_test` ("layerwise startup K must be a block multiple of at least two blocks"), `qwen3_5_layerwise_program_query_test` ("loaded components do not match the requested execution options"), `layerwise_multiowner_test` ("active request feedback entitlement exceeds the shared metadata limit"), `p1_options` ("unsupported KVMem combination accepted: case=1 storage=0"). The merge touched **no** KVMem or layerwise file (zero hits in the 258-file diff): pre-existing on the KVMem line, consistent with `.memory/kvmem-layerwise-cannot-run-on-the-tp4-production-route.md` |
| pre-existing on the deployed control | 3 | `hadamard_transform_test` (`embedding_rotated: table must be a supported ternary`), `sliding_window_attention_test` (`invalid envelope or token interval`), `artifact_writer_interop_test` (`C++ reading differs from known Python writer input bytes`): none of these files moved after the KVMem replay and the v4 interop landed on 2026-12-07/08, so none of them moved with this merge |
| needs attention | 3 | below |

1. **`moe_route_test` — tolerance, not routing.** `T=300 bf16 E=512 update R=16 gated weights:
   max_abs=7.33e-06 max_rel=2.72e-05` on a value of 0.502, about one bf16 ulp. Upstream's `61ecf28f4`
   added the `moe_route/bf16/{2048,2560}` catalog keys **and** these forced-`two_columns` cases in the
   same commit. Re-run with `NINFER_DEVICE_PROFILES=/nonexistent-profile.json` the numbers are
   byte-identical, so the measured entry is not implicated: it is the kernel and its tolerance on
   Turing. Nothing visible at 2.7e-5 relative — the fixed prompt answers identically — but the
   tolerance deserves a `sm_75` re-audit.
2. **`device_profile_test` — the fork's own tripwire, firing as designed.** `FAIL: catalog migration
   changes only the new MXFP8 namespace`, `FAIL: the unsupported Turing catalog remains unchanged`,
   `FAIL: catalog compatibility must be re-audited after any further key/candidate change`. The batch
   added keys, so the audit lists must be extended by hand; the test exists precisely so that a human
   looks at what new keys mean for a pre-Turing card. Small follow-up.
3. **`gdn_replay_fold_test` — unresolved, and the one to watch.** Fails on idle cards with `fold
   modified recurrent source` and `fold recurrent state differs from Nth snapshot` at `L=48/30 Hv=48
   T=32`. The only merged change in that kernel is `__grid_constant__` → `NINFER_GRID_CONSTANT` in
   `src/ops/linear_attention/gated_delta_net/recurrent.cuh`, and `src/ops/common/grid_constant.cuh:5-9`
   expands that to `__grid_constant__` at `__CUDA_ARCH__ >= 700`: a no-op on `sm_75`. The test arrived
   with the KVMem converter replay (`95373aac7`, 2026-12-07) and has never run here on idle cards — on
   2026-12-07/08 the whole KVMem group was skipped, and under live production it fails differently
   (`cudaMalloc failed: out of memory`). Probably not from this merge, but folded GDN state replay is
   exactly what shows up as silent drift over a long context, and the line's only numeric evidence for
   this merge is the fixed-prompt greedy pair, which it passes. Settle it with an idle A/B against
   `e6cca440a`, or a bit-exactness probe between `build/ninfer-serve.premerge` and the merged binary on
   the same artifact and prompts.

Everything else is in the condition the 2026-12-07 sweep left it.

## What this merge leaves open

1. **`gdn_replay_fold_test`,** for the reason above: the one failure whose cause is not established,
   on the one kernel whose correctness the fixed prompt cannot see.
2. **The `device_profile_test` audit lists,** which need the new keys before the next merge buries the
   tripwire under a known failure.
3. **C4 first-token latency.** 409 ms p50 against 111 ms on the previous line. It has an explanation
   (chunk 2048, four rows, more queued prefill rounds) and no measurement of the alternative: the
   `long` tier's chunk 1024 and the old chunk 4096 are both unmeasured on this topology, and one idle
   afternoon could answer whether the tier is right.
4. **The 44 `gguf_moe_columns` bands re-timed on cards busy with a live server** (2026-12-08), and no
   control start in this window at all: every claim here is about the merged line alone.
5. **The Responses path beyond its unit tests,** the Vision grid fixes, mesh and lane behaviour under
   real traffic, every family but Qwen4-35B-A3B, and every architecture but `75`.
