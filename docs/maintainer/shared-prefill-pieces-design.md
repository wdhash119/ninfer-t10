# Sharing one prefill pass across requests: the pieces work

Status: design, not started. Written 2026-11-29 after measuring, on the production 4xTesla T10 instance,
what a shared prefill pass costs and where it stops. Numbers and refusals below are measured on that box
unless marked *read from code*.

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
route replicates that buffer to the other ranks per layer. The check is at `execution/text.cpp:2423`
(it now prints its own widths):

```
x 5088 columns = 52,101,120 B   forward slot = 36,700,160 B
control 40,720 B                control slot = 114,752 B
partial 104,202,240 B           exchange slot = 7,340,032 B
```

* A pass on this deployment is **3584 columns** wide: `effective_prefill_chunk = min(prefill_chunk,
  plan.capacity)` (`planning/startup.cpp:145`), and capacity is 3584 here, so `--prefill-chunk 4096` runs
  3584. Values above capacity are inert.
* The forward slot is exactly one effective chunk: 3584 × 5120 × 2 B = 36,700,160 B.

Widening the links instead of using pieces is unaffordable: forward slots doubled (~+440 MB per rank over
three links × `round_slots = 4`) and the fp32 partial slot raised 14× (7.34 MB → 104 MB, ≈ +1.2 GB per
rank), against **1.54 GiB free per card** after KV. Pieces cost no device memory, which is why they are the
route.

## How pieces work today

`kTensorParallelPieceColumns = 384`, `TensorParallelExchange::kPieces = 4`. The gate
(`execution/text.cpp:2576-2580`) admits pieces only when all of:

1. `ph == Phase::Prefill`, and no logprob `Tap` is enabled;
2. **every layer is a dense FFN** — a MoE layer would serve each piece's tokens separately and re-read most
   expert weights per piece. Verified for this artifact: all 64 layers are `mlp/gate`, `mlp/up`, `mlp/down`
   with no expert tensors, so the condition holds;
3. `positions == nullptr`, `steering_ == nullptr`;
4. **`active_segments_.empty()`** and `active_sequence_batch_ == 0` — i.e. exactly one sequence owns the
   pass;
5. `active_causal_attention_envelope_ != nullptr`, and the packed control tensors are one int32 array of
   `T` positions and one of `T` rope positions, with no `valid_columns` mask;
6. `T >= 2 * 384`.

Per piece, the loop slices positions and rope to `[column, column + pieces)` and derives a
**single** causal envelope for the piece by pushing it back by `behind = T - column - piece.columns` — the
keys a column may attend to are all *earlier columns of the same sequence*. That arithmetic assumes one
sequence.

## Why the batched pass cannot take them today (read from code)

The batched pass sets `active_segments_` and `active_sequence_batch_` (its attention is per segment), and it
passes an explicit `positions` tensor. So gate terms 3 and 4 fail — and even with them relaxed, a piece
would need **one envelope per (piece, segment) pair**, because each segment has its own ordering and its own
"keys behind" count, while the current loop computes one envelope for the whole piece.

## Design

Represent a piece as the column interval `[c, c + n)` of the pass (columns are segments concatenated in
`SegmentBinding{column, columns}` order), plus, for every segment overlapping that interval, the segment's
own view of the piece:

* `segment_slice = [max(c, seg.column) - seg.column, min(c + n, seg.column + seg.columns) - seg.column)`
* `behind = seg.columns - (slice_end)` — per segment, replacing the single `T - column - piece.columns`
* the piece's envelope = that segment's base envelope pushed back by its own `behind`

Consequences to implement, in order of risk:

1. **Attention**: give the per-segment attention path a per-piece envelope array instead of reading
   `active_causal_attention_envelope_` once per pass. Columns of other segments sit in the same `x` buffer,
   so attention must keep addressing keys through the segment's own KV rows — it already does in the
   un-pieces batched pass; the piece must not widen that range.
2. **GDN layers** (this artifact alternates `attention` and `gdn` layers): a piece boundary in the middle of
   a segment must not replay that segment's conv/recurrent state twice, and two segments update two
   different `state_destination_slot`s — a piece touching both must update each once, in column order. The
   single-sequence piece loop already keeps state advancing across pieces; check that the batched route's
   per-segment slots survive slicing.
3. **Control slicing**: positions and rope for the batched pass are already concatenated per pass
   (`positions_host`, `rope_positions_host`), so slicing them per piece is the same code as today. The
   gate's `numel() == T` checks hold for a batched pass.
4. **The gate**: allow pieces for a batched prefill when terms 1, 2, 5, 6 hold and terms 3/4 are replaced by
   the per-segment forms above. Keep it behind the same probe switch
   (`NINFER_PREFILL_BATCH_STAGED`) until a folded run matches the serialized runs text for text.

Out of scope for the first cut: branches (`SegmentOutput::Read`), logprob taps, steering, media segments,
and any pass where a lane has a pending capture or a drafter frontier — those are separate refusals
(`captures_pending`, `initial_mtp_extent`, `drafter_frontier`) that must be solved before production's own
configuration can fold at all.

## Acceptance

Reuse the probes already on this box (see `.memory/manual-server-probe-recipe.md`):

* `/tmp/probe_fold_correct.sh` — same prompts, fold off vs fold on; the gate is byte-identical text
  (`sha` per response) plus `shared_prefill_passes >= 1` in the on arm.
* `/tmp/probe_fold.py` with `--a-tokens`/`--b-tokens` chosen so both lanes' columns fit inside the folded
  pass, e.g. after this change a 3584 + 3584 pair.
* Measure under `--no-prefix-reuse --spec none` (the arms in `/tmp/ninfer_nocache_mtpoff.sh`), since with
  reuse and MTP on, `captures_pending` and `initial_mtp_extent` refuse the unit long before pieces matter.
  The production-ready configuration additionally needs those two solved.

Success means: a folded pass carrying **two lanes' full chunks** (≈ 7168 columns) runs, is text-identical
to the serialized runs, and moves the pair's elapsed by materially more than the +2.5% measured at 1792
columns. If it does not, the ~2x reading of block AA is wrong for this hardware and the shared-pass line
closes with the number attached.
