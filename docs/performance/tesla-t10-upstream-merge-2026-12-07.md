# Tesla T10: upstream merge of 2026-12-07 (68 commits), measured on the line

Host: `wsdev` (4× Tesla T10, TU102GL, `sm_75`, 56 SM, 4 MiB L2, 16 GiB, PCIe Gen3, no NVLink),
CUDA 13.4 / NVCC 13.4.92, `-DCMAKE_CUDA_ARCHITECTURES=75`, Release, tree `/public/src/ninfer-t10`.

* **Control**: the binary the line was running, build
  `2026-12-06.2+2026-12-06.2-82-g6ee504a20` (tree `6ee504a2`, an ancestor of the pre-merge
  `bff9356c4`), recorded in the service log at its 13:59 start on this machine with the
  `mesh-long` launcher profile. That binary is not kept — the merged build replaced it in place —
  so this is a comparison against recorded lines, not an interleaved A/B
  ([No control rerun](#no-control-rerun)).
* **Treatment**: `9241a8fc2` — this tree after merging 68 upstream commits, upstream
  `2026-12-06.2` (`bd9571385`) → `ca4b29d3c`, which carries the tags `2026-12-06.3` …
  `2026-12-07.2`; upstream's range is 196 files, +7,914/−1,651. Build
  `2026-12-07.2+2026-12-07.2-89-g9241a8fc2`. The version base moved to upstream's own newest tag
  with the merge, which is what `git describe` now picks.

## What conflicted

Two files.

* `README.md` — the fork's README is kept whole, as in every previous merge (235 lines against
  upstream's 902; upstream's side of the conflicts was its novelty list and its sponsor notes).
* `src/models/qwen4_exp/executor.cpp`, `bind_segments()` — upstream wrapped the decode-graph capture
  in a `pdl::ArchScope` (`definition.capture(stream, [&]{ const pdl::ArchScope dependents; … })`),
  and the fork captures the same graph on the **tensor-parallel group leader's** stream
  (`leader = tensor() ? group_begin(segment.rank) : segment.rank`) rather than on
  `ranks[segment.rank].stream`. Both are taken: the fork's `leader` and upstream's scope.
  Nothing changes on a `75` build: `pdl::arch_dependent()` is false unless the device reports
  `major >= 9` (`src/core/pdl_arch.cuh:100-127`), and upstream says the same thing in the commit
  that introduced the scope — "Cards that run the sm_80 to sm_89 code or the 120a code take the
  side chains without tensor parallelism; Turing and Volta cards, not measured, keep stream order"
  (`0c8a162e1`). The scope is kept for parity with the multi-arch builds, not because it does
  anything here.

Fifteen more files were touched by both sides and merged without hand editing:
`include/ninfer/engine_options.h`, `docs/qwen4-35b-a3b.md`, `docs/serving.md`,
`src/models/qwen3_5/execution/{parameters,text}.{cpp,h}`, `src/models/qwen3_5/program/program_impl.cpp`,
`src/models/qwen4_exp/executor.h`, `src/ops/linear/gguf/sources.cmake`, `src/ops/linear/linear.cpp`,
`src/runtime/engine/model_instance.cpp`, `src/runtime/engine/qwen4_exp_core.cpp`,
`src/serve/{operational_log,serve_options}.cpp` and `tests/README.md`.
The range deletes two files, both packaging (`cmake/PruneCudaPtx.cmake` and
`tests/release/test_cuda_archive_pruning.py`), and renames none; no SM75 unit is touched — the
Marlin-like branch, `nvfp4_turing_qpn`, and the `w4_cublas` prefill units are unchanged
(`git diff --name-only 2026-12-06.2..ca4b29d3c` has no `sm75`, `marlin`, `nvfp4_turing` or
`w4_cublas` row).

## What the batch brings to a Turing card — and what it does not

* **The weight read-ahead launches nothing here.** The batch's headline is reading a pass's weights
  into L2 ahead of the kernels that take them (`dd2ae4d39`, `ef65d13cb`, `7a6e233fe`), which upstream
  measures at +17% decode on an RTX 5090. Two gates close it on this machine: the budget is zero for
  a card whose L2 is under 16 MiB (`include/ninfer/ops/moe_expert_prefetch.h:79`,
  `src/ops/moe_experts/moe_expert_prefetch.cu:274-277`) and the T10 reports **4 MiB**, and a rank
  under tensor parallelism has no budget at all, because with two idle lanes every graph replayed 7%
  slower on the cards that do have the cache (`src/models/qwen4_exp/executor.cpp:1796-1797`, and the
  comment at `:2990-2993`). `weight_read_ahead_budget()` returns 0 for this device and no lane is
  ever created. The same commit keeps the Q8 read-as-stored projection off Turing and Volta
  ("Turing and Volta cards keep their routes", `docs/qwen4-35b-a3b.md`), and it notes that only
  non-GGUF conversions change tokens — this line runs GGUF artifacts, so nothing moves.
* **One call for a step's sequences does reach `75`, and is unmeasured.** The batched forms —
  a layer's one-token parts projected in one call (`b4a85cd56`), the convolutions and recurrences of
  several sequences in one launch (`6dce338a5`), and the executor that takes a step's sequences in
  one call (`ef65d13cb`) — run wherever the shapes fit (up to 64 columns for a GGUF projection).
  The line runs four lanes, so this is the one merged path with a plausible effect on T10 decode.
  It was not measured ([Not measured](#not-measured)).
* **Two workspace fixes, no footprint change.** `cbc0ab7d9` sizes a rank's GDN workspace by the
  heads that rank runs and `28a4d2729` sizes the GGUF MoE workspace by the model's expert shape.
  This configuration's numbers are already those shapes, and the lines are identical to the
  control: workspace 12,175 MiB total, 2.92 / 2.92 / 3.14 / 2.92 GiB per device, state 16,568 MiB.
* **Shared host image pages are now the default** (`4dd9a2934`, `059c5b168`; Hy4-Flash gets its own
  default in `5a5798705`). On this line the startup block says
  `context cache | host images 8.00 GiB, shared pages` where it said `host images 8.00 GiB`. The
  budget and the capacity line are unchanged, so no device memory moved; what shares pages is the
  host tier's copy of a conversation's context images.
* **Startup probes less** (`d04a046f7`, probe a device only while it is in use). Engine ready went
  31.0 s → 32.1 s across one start each ([Result](#result)); both had a stored profile, so the
  difference is not route timing and the two runs are one sample each.
* **Not this machine**: the WDDM host-image pin budget (#660, Windows), the NVLink and NVML peer
  probes (#654, no NVLink here), the Blackwell tensor-core NVFP4 expert forms and their PDL chains
  (`406e7bb49`, `c2af73ad7`, `91612ba61` — `sm_120a`), the ModelOpt NVFP4 import (`fa4155a29`), and
  the release packaging with a pruned static cuBLAS and shrunken multi-arch device code
  (`3a6744362`, `8b3b5a43f`, `1c232e1fc`) — the fork builds one architecture from source.
* **Artifacts worth a look**: upstream published Qwen4-35B-A3B [GSQ-RCO IQ2_S and IQ3_S]
  (`a18851a9a`) and an [NVFP4 Abliterated] (`5a0347a93`) conversion. The IQ2_S / IQ3_S tiers are the
  ones that matter to a 16 GiB card; neither is measured here.
* `6066db14e` (finish a speculative round's request after the round commits) and `d3c71633a` (a
  scoring Engine of a family with state images starts again) are runtime fixes this line does not
  exercise: `mesh-long` runs `--spec none` on purpose
  ([the speculative-decoding report](tesla-t10-qwen4-speculative-decoding-2026-12-07.md)).

## The catalog moved again: the line had to be recalibrated

`ec9acb7db` (`ops: keep the compiled small-T tiers of 16 query heads over 2 KV heads`) pruned two
candidates from the small-T attention tier lists — `2x4x32` from the one-row-tile list and
`8x2x32e` from the two-row-tile list (`src/calibration/route_catalog.cpp:163-173`). The key set is
unchanged, 125 keys for the Turing tier, but the digest moved:

```
WARN engine | …/device-profiles.json: the entry for nvidia-tesla-t10-sm75 was calibrated against
route catalog b5ec17354a974e7f (build 2026-12-05.1-69-gcdc25cd5-dirty), this build's is
b6194792580e7d69; it is ignored. Recalibrate (ninfer-calibrate, or --device-profile calibrate)
```

That is the cheapest form of the check the [README](../../README.md#build) asks for after a merge:
one start with any model path, and grep the first lines for `device profile` — the entry is either
accepted (`device profile nvidia-tesla-t10-sm75: 125 routed keys (ninfer-calibrate on Tesla T10)`)
or refused, and a refused entry means the engine times the routes inside every start.

No schedule was lost with the digest. The stored entry never selected `2x4x32`, and the four keys
that select `8x2x32e` (`attn_i8_small/h24/{int8,rk2v4-e8,rk4v4-e8,rk4v4,rk8v4}/w1`, at the
1,048,576-token band) sit on the **one**-row-tile list, which keeps it; the pruning only removed it
from the two-row-tile list. So the refusal was about the digest alone, and re-measuring was
expected to land on the same winners rather than on a hunt for a replaced route.

On idle cards (production stopped, `nvidia-smi --query-compute-apps` empty):

```
calibration: 125 keys measured, 102 routed off the compiled route in 241.8 s
stored 125 measured keys for nvidia-tesla-t10-sm75 (56 SMs, route catalog b6194792580e7d69)
```

The entry before the merge also routed 102 keys off the compiled table. Comparing the two entries
(`profiles/bench/t10-upstream-merge-20261207/device-profiles.{pre-merge-b5ec17354a974e7f,post-merge}.json`):

* 16 of 125 keys changed their band table, 21 band values in all.
* **20 of the 21 sit below the 1,048,576-token band** — the 8,192 and 65,536 bands, where the two
  `16x1x32` ↔ `16x1x32e` and `8x2x32q` ↔ `8x2x32qe` swaps trade places and a few keys gain a band
  in which a measured route now beats the compiled schedule (`gguf_moe_columns/q4_0/spread` routes
  at 2 and 4 columns where it used to stand at 8).
* The single band-≥1 M change is `attn_i8_small/h24/rk8v4/w5` at 1,048,576 (`8x2x32q` → `8x2x32qe`),
  on the `rk8v4` KV format; this launch line runs `rk4v4`, whose `w5` entry is untouched.

The stored entry's `calibration.ninfer_build` still reads `2026-12-06.2-86-gbff9356c4-dirty`, the
build that ran `ninfer-calibrate`; the live binary says `2026-12-07.2-89-g9241a8fc2`. That field is
cosmetic — the engine matches a stored entry on `calibration.route_catalog` alone.

## Method

One window, scripted
([`profiles/bench/t10-upstream-merge-20261207/recalibrate_gate.sh`](../../profiles/bench),
`profiles/` is git-ignored; the scripts are kept in the tree for the next merge):

1. Stop `:8123` by the listener's own argv (`pgrep -f 'ninfer-serve .*--port 8123'`), then wait for
   `nvidia-smi --query-compute-apps=pid` to go empty — a process exiting is not the memory being
   released, and a server started inside that window dies at weight load.
2. `build/apps/ninfer-calibrate --device 0` on the idle cards (241.8 s), both profile files copied
   aside first.
3. Restart through the launcher, never around it: `PROFILE=mesh-long PORT=8123 setsid nohup bash
   /public/llm/ninfer-qwen4-35b-a3b-uncensored-q4.sh dummy >> … 2>&1 &`. `PORT` must be set
   explicitly: the script's own `PORT=${PORT:-8123}` inherits whatever the harness exported.
4. Prove the restart by a **changed PID**, not by `/health` alone, then read the startup block.
5. Probe the API with thinking off — see [the probe gotcha](#the-probe-that-looks-like-a-dead-engine).

Downtime actually taken: 4 min 05 s (stop 18:32:11 → listening 18:36:48) for the calibration, plus a
1 min restart when the binary was rebuilt from the committed merge so its version line names the
merge commit (`git describe` had stamped the first build `…-86-gbff9356c4-dirty`, with the merge
still uncommitted).

### The probe that looks like a dead engine

The first smoke read `content` and got an empty string three times with `completion_tokens` at the
cap, which looks like a broken engine after a merge. This artifact answers with reasoning by
default: the text arrives in `reasoning_content` and `content` stays empty until the reasoning
closes. The gate prompt has to ask for it:
`"chat_template_kwargs": {"enable_thinking": false}` (the same switch `tools/bench/serve_load.py:202`
sets). With it, greedy answers come back in `content` and repeat bit for bit.

## Result

| Line | Control `6ee504a2` (13:59) | Merged `9241a8fc2` (18:36 / 19:38) |
|---|---|---|
| Route catalog accepted | `125 routed keys (ninfer-calibrate on Tesla T10)`, `b5ec17354a974e7f` | same line, `b6194792580e7d69` |
| `engine ready` total | 31.0 s | 31.9 s / 32.1 s |
| `weights ready` | 26.6 GiB, 14.5 s, 1.83 GiB/s | 26.6 GiB, 15.4 s / 15.6 s, 1.73 / 1.71 GiB/s |
| `capacity` | KV 2,097,152 tokens, rk4v4, explicit · runtime 28.1 GiB · free 2.24 GiB | identical, both starts |
| Per card (dev 0-3) | weights 5.99 / 6.00 / 7.09 / 6.70 GiB · state 4.05 / 4.05 / 4.04 / 4.04 · workspace 2.92 / 2.92 / 3.14 / 2.92 | identical, both starts |
| `CUDA graphs ready` | 2.6 s | 2.6 s |
| Context cache | `host images 8.00 GiB` | `host images 8.00 GiB, shared pages` |
| Fixed greedy answer | not probed on this artifact | `ORCHID=493817 COLOR=COBALT`, twice, identical |

The plan is unchanged to the byte: same KV pool, same per-card state and workspace, same free
memory, so the merge neither bought nor cost room on the cards. The startup times move by ~1 s on
single starts, which is inside the run-to-run spread this box shows; nothing in the batch claims a
start-up win on `75`.

## Tests

`cmake --build build --target ninfer_tests -j12` — 278 s, 0 errors. `ctest --test-dir build -j4`
with production left live on the cards (1.4-2.7 GiB free per card): **382 of 409 passed**. The 27
failures were then classified by re-running them serially and reading each first error line
(`profiles/bench/t10-upstream-merge-20261207/{ctest-first-pass,tests-serial-rerun,tests-serial-alias-rerun}.log`):

* **10 pass as soon as they are not competing for the card** — `linear_q6_a16`, `linear_q8_a16`,
  `linear_rowsplit_runtime_shape`, `qsa_indexer`, `vocabulary_transcode`, `linear_gguf_mmq_store`,
  `qwen4_exp_hybrid_experts`, `softmax_attention_position_split`, `softmax_attention_pack_gqa`,
  `attn_input_proj_legacy_routes`. The `qwen4_exp_hybrid_experts` case is the instructive one: under
  `-j4` it failed with `hybrid cache ignored its byte budget` and ends `HYBRID_EXPERT_ORACLE_PASS`
  alone, because four concurrent test processes share the host budget the case measures.
* **8 are still device memory**, needing more than production leaves: `gdn_replay_fold`,
  `gdn_replay_fold_wide`, `moe_experts`, `linear_bf16_a16`, `linear_fp8_a16` and the two
  `*_legacy_routes` twins of the last two, plus `sparse_moe_streaming`
  (`expert delivery: a layer bank needs 855638016 device bytes, but only 842661888 remain`).
* **7 are `75`-build refusals this fork already records** — see [the 2026-11-27 merge
  report](tesla-t10-upstream-merge-2026-11-27.md#tests): `this build selects the legacy Linear table
  only` (`src/ops/linear/common/route_table.cpp:238`) for `linear_nvfp4_int8`,
  `linear_nvfp4_int8_fused_norm`, `gdn_input_proj_conv_snapshot` and its `legacy_routes` twin; and
  `NVFP4 A4 / FP8 A8 execution requires an sm_120a / sm_100a GPU` for `linear_swiglu_nvfp4`,
  `linear_swiglu_nvfp4_legacy_routes`, `tma_shared_card`.
* **1 is the environment**: `chat_templates_test` → `ModuleNotFoundError: No module named 'jinja2'`
  in `tests/text/test_chat_templates.py:11`.
* **1 is not built here**: `hy4_flash_prompt_staging_real_test` is registered and reported `Not Run`
  because this configuration builds no `*_real_test` executable for it.

Nothing in the list points at the merge. A clean 409/409 still needs the cards idle for those eight.

## Not measured

* **The mesh gate rows.** The regression gate the [mesh report](tesla-t10-qwen4-tp2pp2-2026-12-06.md)
  carries — steady 85.7 / 141.4 / 197.3 tok/s at 1 / 2 / 4 clients on `5894379` — was not re-run:
  it wants 20-30 idle minutes and an auth-less instance on `:8094`, and the window was scoped to
  recalibration and the startup smoke. Until it is run, the decode-side effect of the batched
  one-call forms on this line is an open question.
* **No control rerun.** The `6ee504a2` binary was overwritten in place, so the table compares the
  merged start against the recorded control start rather than interleaving the two. The startup and
  capacity lines are not throughput-sensitive, which is why that is acceptable for what the table
  claims.
* Prefill and decode rates, concurrent lanes, the Vision overlay path, prefix-cache hits, answer
  quality beyond the fixed prompt, every family but Qwen4-35B-A3B, and architectures other than `75`
  (upstream's Ampere and Blackwell paths are compiled out of this build, not merely unused).

## Operations

* **What is live**: `/public/llm/ninfer-qwen4-35b-a3b-uncensored-q4.sh` with `PROFILE=mesh-long
  PORT=8123`, artifact `qwen4-35b-a3b-uncensored-ud-q4_k_xl-q8-engram.ninfer`, log
  `/public/llm/ninfer-qwen4-35b-a3b-uncensored.log`, build line
  `2026-12-07.2+2026-12-07.2-89-g9241a8fc2`. Its startup block is in
  `profiles/bench/t10-upstream-merge-20261207/startup-mergecommit.log`.
* **Rollback is two artifacts, not one.** A rollback to a pre-merge binary must also restore the
  profile it was calibrated under —
  `profiles/bench/t10-upstream-merge-20261207/device-profiles.pre-merge-b5ec17354a974e7f.json` over
  `~/.cache/ninfer/device-profiles.json` — because an entry is keyed to the digest of the build that
  measured it: the old binary refuses `b6194792580e7d69` and starts timing routes again, ~4 min a
  start. `build/ninfer-serve.premerge` is kept; note it is the merged-but-uncommitted build
  (`…-86-gbff9356c4-dirty`), not the control, so a rollback to `6ee504a2` means rebuilding.
* **The catalog check before the re-measurement**: start any binary with any path and read the first
  lines. It costs one process, no GPU memory worth mentioning, and it is the only check that
  distinguishes "the entry stands" from "the entry is refused" without burning a calibration on a
  loaded card.
* Calibration itself: 241.8 s with four idle cards. Measure with the cards genuinely idle — the
  timings are what the entry stores, and a run alongside a loaded instance writes a worse entry than
  the one it replaces.
