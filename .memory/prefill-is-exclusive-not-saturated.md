---
name: prefill-is-exclusive-not-saturated
description: On T10 4xTP, prefill runs one-at-a-time across the whole TP group — aggregate prefill is flat at ~920 tok/s from C1 to C4 at 128K while a single prefill uses only ~19% of tensor-core peak, so P2-5 mixed batching has a real ~2x ceiling and --concurrent-prefill does not mean prefill+prefill overlap
type: project-fact
---

Measured 2026-11-29 on production shape (128K prompt, 32 decode tokens, distinct per-lane prompts so no
reuse inflation; `matrix-aa2-c128`):

| concurrency | computed per request | aggregate prefill | TTFT mean |
|---:|---:|---:|---:|
| 1 | 130,048 | 931 tok/s | 139.5 s |
| 2 | 130,060 | 922 tok/s (**1.0×**) | 217.2 s |
| 4 | 130,060 | 873 tok/s (**0.94×**) | 405.1 s |

Two concurrent prefills buy exactly one prefill's throughput, and four are 6% worse than perfect
serialization. The TTFT ladder (139.5 / 217.2 / 405.1) matches strict serialization
(140, (140+280)/2, (140+280+420+560)/4), not "overlap with contention".

**Why it never shares, measured guard by guard (2026-11-29).** `prefill_batch_unit()` now names its
refusals (`refuse("...")`); `NINFER_PREFILL_BATCH_WHY=1` prints the first one, `NINFER_PREFILL_BATCH_STAGED=1`
lets a TP-dealt model offer units at all (a batch card that never calls `set_stage_runtime` makes
`run_layers` throw "a split model needs its stage runtime", `execution/text.cpp:2868`). On production:

1. Stage route allowed → the only refusal is `captures_pending (1 left; next frontier 1627 of 1628,
   rewrite=0 shared=0 long_anchor=1)`: every fresh prompt schedules a capture one token before its end.
2. `--no-endpoint-anchors` → same refusal. `--max-long-anchors-per-continuation 0` → same refusal.
   `--max-private-continuations 0` → the server will not start (`context cache max_private_continuations
   must cover every active request`, it must be ≥ `--max-concurrency`). **The prompt-end capture is
   structural in legacy cache mode; no knob removes it.**
3. `--no-prefix-reuse` (captures gone, units offered, nothing printed) → `shared_prefill_passes` is *still*
   0, but the shape changes: each lane's own 1.6K chunk takes its usual ~1.37 s instead of one lane paying
   2.77 s. The fold needs a second lane already staged when a lane's step is taken; with 1.6K one-chunk
   prompts that moment never arrives. Admission is not the blocker — `/v1/load` polled during the overlap
   shows `requests.prefilling` reaching 2.

MTP (`drafter_frontier`) and the chat-template `rewrite_frontier` are checked *after* `captures_pending` and
never became the first refusal in any arm.

**The fold works on a dealt model, and it is correct (measured 2026-11-29).** With prefix reuse and MTP
off and `NINFER_PREFILL_BATCH_STAGED=1`, staggering B into A's second chunk produced
`shared_prefill_passes: 1 / shared_prefill_requests: 2` in every round, and the generated text was
byte-identical to the unfolded runs (same sha across six runs). The execution-layer precondition
(`execution/text.cpp:3279`: `prefill_hidden_.data == nullptr || mtp_enabled() ||
parameters_.text.split_execution()`) is therefore about *never having been run*, not about a layout
conflict: `prefill_final_batch` packs all segments into one column buffer of at most `prefill_chunk_`
columns, and `run_layers` routes it through `run_tensor_parallel` like any other pass.

**The prize is limited by unit capacity, not by the capture work.** Only A's *last* chunk could fold (one
of four chunks), and the fold's shape is: the late lane saves a whole pass, the lane already running waits
for the combined pass. Measured: pair elapsed +2.5% (8.20 → 8.00 s), the late lane's wall/TTFT +5%, the
running lane −12%. The ~2× from block AA needs *most* chunks paired, i.e.
`prefill_batch_capacity()` (currently exactly one chunk's tokens, `program.cpp:471`) widened to N chunks,
with `remaining > prefill_chunk` in `prefill.cpp` and the `prefill_hidden` buffer (hidden × chunk) widened
with it.

**Still required before production's own configuration can fold at all:** `captures_pending` (one capture
two tokens before every fresh prompt's end — see above, no knob removes it) and, with MTP on,
`initial_mtp_extent`. Both were switched off to observe the fold; with reuse on and MTP on, those two are
what refuse.

**Switches left in the tree, all default off:** `NINFER_PREFILL_BATCH_STAGED=1` allows both the unit offer
and the batched pass's split-execution precondition; `NINFER_PREFILL_BATCH_WHY=1` prints the first refusal
reason per reason string. Startup prints `prefill batch | one-pass route on|off` (route test only).

**Startup readout:** the log prints `prefill batch | one-pass route on|off` (`src/serve/operational_log.cpp`,
from `GenerationService::batches_prefill()` → `Engine::runs_branches()` → `Program::runs_branched_reads()`).
That line is the *route test* only; whether lanes are actually offered units is decided by
`prefill_batch_unit`, whose reasons come from `NINFER_PREFILL_BATCH_WHY=1`.

**Why:** it is not a saturated GPU. A single 128K prefill at 933 tok/s is ~50 TFLOP/s aggregate for a 27B
model, about **19% of 4×T10 FP16 tensor-core peak**, and it is nowhere near the weight-bandwidth wall
either (chunk 4096 amortises weights to ~10.6 GB/s against ~1,320 GB/s of aggregate capability). The wall
is the execution shape, stated in `src/runtime/engine/scheduler.h:235-252` (a family-agnostic scheduler):
"prefill units are interleaved one chunk per worker boundary" — different requests' prefill chunks take
turns, they do not batch. Reading the flag surface precisely: `concurrent_prefill_` only gates
*admission* (`should_attempt_admission` → `(concurrent_prefill_ || prefill_lanes_ == 0 ||
staged_prefills_share)`), i.e. with it on other requests can be admitted while a prefill is in flight; it
never puts two prefill chunks in one forward. The shared-pass path does exist but only for
`staged_prefills_share`: every staged prefill has only its last chunk left, and those short tails share
one pass — which is also why C4 measured 6% worse than perfect serialization (extra admission/handoff).

**How to apply:** any prefill throughput proposal must say which wall it moves. Kernel scheduling (P2-1)
chases the 80% idle compute and is the hard road (QPN regressed three times). P2-5 (put two requests'
prefill chunks in one forward) converts the same idle compute into aggregate throughput with a ~2× ceiling
at C2 and more at C4, and it is the only structural step up for long-prompt traffic. Cheap sweeps are
already exhausted: prompt splits (`NINFER_PROMPT_SPLITS`) lose at 64K, 128K and 256K, and the loss grows
with length (`[[../docs/performance/tesla-t10-optimization-plan-2026-11-27.md]]` 变更 26).

Two harness gotchas this measurement needed, both fixed in `profiles/bench/t10-optimization/bench_v2.py`:
the `concurrency` suite **ignores fixtures** (it always sends the AIME decode fixture), so long-prompt
concurrency points must use the `context` suite, which honours the fixture and sizes its thread pool off
`concurrency`; and the `context` suite used to send N byte-identical prompts, which turns a serialization
measurement into a reuse measurement (a re-sent 164,901-token prompt hits 99% of its prefix and prefills
in 2.1 s). It now prepends a per-lane session marker when `concurrency > 1`.

**Widening unit capacity to two chunks hits a chain of "one chunk" invariants — the last one is the P2P
link slot.** Behind the same switch, `prefill_batch_capacity()`, the unit guard and `prefill_hidden` were
widened, and the pass then refused in this order (each fixed, probe-gated): `prefill_final_batch`'s column
assertion → `advance_prefill_batch`'s `columns > prefill_chunk` → **`a tensor-parallel pass exceeds its
links`** (`execution/text.cpp:2423`: `x.bytes() > runtime.forward.front().slot_bytes()`). A single-lane
4096-column chunk passes on the same links because at T ≥ 768 it streams as pieces
(`kTensorParallelPieceColumns = 384`); **the batched pass has no pieces**, so one pass presses all its
columns into one slot. Measured acceptance: 1792 columns fold fine, 4094 columns 500. And capacity alone is
not a free win: two 8K prompts folded *zero* times at capacity 2 chunks, because tokenized 8312 > 8192
refuses both lanes — a prompt must land in the `(N-1)·chunk < len ≤ N·chunk` band for an N-chunk unit to
mean anything.

**Ceiling, measured:** at the merge width the links accept today the win is single-digit (change 32: pair
+2.5%, late lane +5%, running lane −12%). Reaching the ~2× needs three things in three other subsystems:
pieces in the batched pass (or larger prefill P2P forward slots), per-lane captures inside a batched step
(no knob removes the capture), and MTP coexistence (`initial_mtp_extent` in the guard, `mtp_enabled()` in
the pass assertion).

**A prefill pass on this deployment is 3584 columns wide, not 4096.**
`effective_prefill_chunk = min(plan.prefill_chunk, plan.capacity)` (`planning/startup.cpp:145`) and
`plan.capacity` is 3584 here, so `--prefill-chunk 4096` runs 3584-column chunks and **sweeping the chunk
size upward (8192, 16384) is inert** — only values below capacity do anything. The P2P forward slot is
sized to exactly one effective chunk (36,700,160 B = 3584 × 5120 × 2), measured from the throw at
`execution/text.cpp:2423`, which now prints the widths (x columns/bytes vs forward slot, control, partial
vs exchange slot).

**Widening the links to two chunks is not affordable; pieces are.** A two-chunk fold needs the forward
slot doubled (~73 MB, ≈ +440 MB per rank over three links × 4 slots) and the fp32 partial slot raised 14×
(7.34 MB → 104 MB, ≈ +1.2 GB per rank), against 1.54 GiB free per card after KV. Single-lane 3584-column
chunks ride the same links because at T ≥ 768 prefill streams as pieces (`kTensorParallelPieceColumns =
384`, `kPieces = 4`), which costs no memory. The batched pass fails the pieces gate (`text.cpp:2576-2580`
requires `!positions`, and a piece's `envelope`/`behind` describe one contiguous segment), so P2-5's
implementation work is **teaching the pieces loop per-segment positions and per-segment causal envelopes**.

**The design for the pieces work is written:** `docs/maintainer/shared-prefill-pieces-design.md`
(gate conditions, the per-(piece, segment) envelope formula, the GDN state-boundary trap, and the
acceptance probes). The artifact is dense-FFN on all 64 layers, so the pieces gate's `dense` condition
holds for this model.

**Related:** [[prefill-reuse-depth-dominates-ttft]], [[p1-1a-closed-prefill-mmq-local-optimum]],
[[prefill-cublas-needs-row-split]], [[c8-decode-is-gpu-bound-not-launch-bound]],
[[tp-exchange-protocol-floor]], [[manual-server-probe-recipe]]
