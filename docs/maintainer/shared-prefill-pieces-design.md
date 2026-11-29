# Sharing one prefill pass across requests: the pieces work

Status: the pieces work is written, behind the probe switch; the folded run it opens has **not been
measured yet**. Written 2026-11-29 after measuring, on the production 4xTesla T10 instance, what a shared
prefill pass costs and where it stops; the same evening the code landed and two numbers in the first
draft turned out to be wrong (below). Numbers and refusals are measured on that box unless marked *read
from code*.

## What is already true (measured)

* Folding two requests into one prefill pass **runs on this tensor-parallel-dealt model and is correct**:
  unfolded and folded runs produced byte-identical text (six runs, same sha), with
  `shared_prefill_passes: 1 / shared_prefill_requests: 2` in every staggered round.
* At the merge width the links accept today the win is small: **+2.5%** for the pair's elapsed,
  **+5%** for the late lane's TTFT, and **−12%** for the lane that was already running. The fold's shape is:
  the late lane skips a whole pass, the running lane waits for the combined pass.
* The block-AA ceiling (two concurrent 128K prefills buy 1x while a single prefill runs at ~19% of
  tensor-core peak, so ~2x is on the table) has **not** been reached, and cannot be reached at the current
  merge width.

## The wall, in bytes

`TextContext::prefill_final_batch` carries all segments' columns in one buffer, and the tensor-parallel
route replicates that buffer to the other ranks per layer. The check is at `execution/text.cpp`
(`run_tensor_parallel`; it prints its own widths):

```
x 5088 columns = 52,101,120 B   forward slot = 36,700,160 B
control 40,720 B                control slot = 114,752 B
partial 104,202,240 B           exchange slot = 73,400,320 B
```

The first draft wrote the exchange slot as **7,340,032 B**, which made the partial slot look 14x short
and the fix unaffordable. That figure is the *head* of the printed number: the probe client printed
`r.text[:200]` and cut the message mid-digit. The server's own log carries it whole
(`partial 104202240 bytes, slot 73400320`), and it is what the plan says it must be —
`tensor_parallel_slot_bytes = stage_boundary_columns × hidden × 4`, so one slot is exactly one chunk's
FP32 partial, as the forward slot is exactly one chunk's residual. **Read widths from the server log, not
from what a client echoes.**

* A pass on this deployment is **3584 columns** wide: `effective_prefill_chunk = min(prefill_chunk,
  plan.capacity)` (`planning/startup.cpp`), and capacity is 3584 here, so `--prefill-chunk 4096` runs
  3584. Values above capacity are inert.
* The forward slot is exactly one effective chunk: 3584 × 5120 × 2 B = 36,700,160 B.

`stage_boundary_columns` is the one knob that sizes a boundary: the residual slot at `columns × hidden × 2`
bytes, the exchange's partial slot at `columns × hidden × 4`, the control block at 8 words per column, and
the scratch a stage keeps around its layers. Taking it from one chunk to two doubles the first two — 36.7
to 73.4 MB and 73.4 to 146.8 MB per slot — and the startup line `capacity | … | free 1.54 GiB` is what
prices that on this box; it has not been priced yet.

Pieces are still the route, but for a different reason than the first draft gave. A pass that exchanges
**whole** also runs its layers whole, and every layer's workspace is planned for one chunk's columns. A
piece of a two-chunk pass is narrower than a chunk; an uncut two-chunk pass is not, and would want that
arena per rank on top of the doubled links. Cutting the exchange costs no memory; carrying two chunks
through uncut layers does.

## How pieces work today

`kTensorParallelPieceColumns = 384`, `TensorParallelExchange::kPieces = 4`. The gate
(`execution/text.cpp`, `run_tensor_parallel`) admits pieces only when all of:

1. `ph == Phase::Prefill`, and no logprob `Tap` is enabled;
2. **every layer is a dense FFN** — a MoE layer would serve each piece's tokens separately and re-read most
   expert weights per piece. Verified for this artifact: all 64 layers are `mlp/gate`, `mlp/up`, `mlp/down`
   with no expert tensors, so the condition holds;
3. the model does not split attention positions (`tp.shares.front().attention_positions`, which
   `--tensor-attention positions` turns on and production does not pass), and `steering_ == nullptr`;
4. **`active_segments_.empty()`** and `active_sequence_batch_ == 0` — i.e. exactly one sequence owns the
   pass;
5. `active_causal_attention_envelope_ != nullptr`, and the packed control tensors are one int32 array of
   `T` positions and one of `T` rope positions, with no `valid_columns` mask;
6. `T >= 2 * 384`;
7. and on this box, **pieces are off**: they are cut on Turing, where the narrow projection tiles and the
   side-stream synchronization lose to a whole-chunk exchange (`NINFER_TP_PROMPT_PIECES=1` restores them).
   These cards report compute capability 7.5, so the folded pass needs that switch too.

Per piece, the loop slices positions and rope to `[column, column + pieces)` and derives a
**single** causal envelope for the piece by pushing it back by `behind = T - column - piece.columns` — the
keys a column may attend to are all *earlier columns of the same sequence*. That arithmetic assumes one
sequence.

## Why the batched pass could not take them

The batched pass sets `active_segments_` (its attention, convolution and recurrent update run per segment),
so gate term 4 fails — and even with it relaxed, a piece would need **one envelope per (piece, segment)
pair**, because each segment has its own ordering and its own count of keys behind the piece, while the
loop computes one envelope for the whole piece. (The first draft also blamed the explicit `positions`
tensor of term 3; that term is about split attention positions, which production does not use.)

## What is implemented

A piece is the column interval `[c, c + n)` of the pass, plus, for every segment overlapping it, that
segment's own view of the piece — `Piece::segments`, one list per rank because each rank reads its own copy
of the packed positions:

* `column = max(c, seg.column) - c`, `columns = min(c + n, seg.column + seg.columns) - max(c, seg.column)`
  — piece-relative, because inside a piece the layers slice their own piece-width buffers
* `positions` sliced out of the piece's own positions, per rank; `kv_table_row` unchanged, since the piece
  must not widen the keys a segment addresses
* `behind = seg.column + seg.columns - slice_end` — per segment — and the view's envelope is the segment's
  envelope pushed back by that much; `Piece::envelope`, which the token-wise work reads, is the widest of
  the piece's views, as the pass between its per-segment calls does
* a piece after the one that starts a segment continues that segment's Gated DeltaNet state from the
  segment's **own destination slot**, which is why a segment whose state goes to scratch (a branch block,
  a negative destination slot) is refused: the next piece would have nothing to read

The layers need no new branch: the per-segment attention, convolution and recurrent update already read
`segment.column/columns`, `segment.positions`, `segment.kv_table_row`, `segment.envelope` and the two state
slots from `active_segments_`, so `piece_step` and the K/V-only loop bind that member to the piece's views
and the same code sees the piece. `segments_slicable` is gate term 4's per-segment form, and it stays
behind the probe switch.

Two pieces of sizing came with it, both behind `execution::shared_pass_chunks(tensor_parallel, device)` —
two chunks only where the probe is on, the model is dealt across devices, **and** the exchange is cut into
pieces, for the arena reason above:

* `stage_boundary_columns` takes the pass width, so the residual, control and partial slots, and the
  scratch around a stage's layers, fit the widest pass the scheduler may fold
* the workspace plan's prefill **roots** (the residual buffer, ids, positions, rope) are sized for the
  folded pass, while the layer bodies stay planned one chunk wide — which is exactly what the pieces buy
* `prefill_hidden`, `prefill_final_batch`'s own precondition, and `Program::prefill_batch_capacity()` read
  the same helper, so a pass wider than one chunk is only ever offered where the plan can hold it

With pieces off — this box's default — the fold therefore stays inside one chunk, and a probe arm cannot
walk into an arena overflow to find out.

Still out of scope: branches (`SegmentOutput::Read`), logprob taps, steering, media segments, and any pass
where a lane has a pending capture or a drafter frontier — separate refusals (`captures_pending`,
`initial_mtp_extent`, `drafter_frontier`) that must be solved before production's own configuration can
fold at all.

## Acceptance

Reuse the probes already on this box (see `.memory/manual-server-probe-recipe.md`):

* `/tmp/probe_fold_correct.sh` — same prompts, fold off vs fold on; the gate is byte-identical text
  (`sha` per response) plus `shared_prefill_passes >= 1` in the on arm.
* `/tmp/probe_fold.py` with `--a-tokens`/`--b-tokens` chosen so both lanes' columns fit inside the folded
  pass, e.g. after this change a 3584 + 3584 pair.
* The on arm needs **both** `NINFER_PREFILL_BATCH_STAGED=1` and `NINFER_TP_PROMPT_PIECES=1`; with pieces
  off the scheduler will not fold past one chunk, which is the arm that measured +2.5%.
* Measure under `--no-prefix-reuse --spec none` (the arms in `/tmp/ninfer_nocache_mtpoff.sh`), since with
  reuse and MTP on, `captures_pending` and `initial_mtp_extent` refuse the unit long before pieces matter.
  The production-ready configuration additionally needs those two solved.
* Read the startup `capacity | …` line of the on arm against the off arm's: that is the price of the
  doubled slots, in KV pages and in free bytes per card. The previous fold probe's numbers were read from
  a truncated client echo; read the server log instead.

Success means: a folded pass carrying **two lanes' full chunks** (≈ 7168 columns) runs, is text-identical
to the serialized runs, and moves the pair's elapsed by materially more than the +2.5% measured at 1792
columns. Two things about piece boundaries decide whether text identity is even expectable:

* The piece step is rounded to 64 columns **in pass coordinates**, and the Gated DeltaNet cuts its
  64-token chunks from the start of the call it is given (`ops/linear_attention/gated_delta_net`). A
  segment whose first column of the pass is not a multiple of 64 therefore gets its chunks cut at an
  offset the serialized run never used, and its columns are not bit-identical — not a bug, a property of
  where the cut falls. A 3584 + 3584 probe is aligned; two lanes of odd remainders are not, and should be
  expected to differ in the last bits, not in text.
* A 7168-column pass cuts pieces of 1792 columns where a 3584-column pass cuts 896, and the Gated
  DeltaNet's two-stage route and the attention route family are both chosen on the column count. The live
  profile has `gdn_two_stage` uncalibrated — so both widths take the chunked route — and the pieces of
  either width are well past the small-T attention widths, so the routes should agree. If they do not,
  say which layer's route moved.

If the folded pair does not beat the serialized pair materially, the ~2x reading of block AA is wrong for
this hardware and the shared-pass line closes with the number attached.
