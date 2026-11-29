---
name: shared-pass-wider-than-one-chunk
description: A shared prefill pass may carry two chunks only where the prompt exchange is cut into pieces - the pieces keep each layer's workspace inside the one-chunk arena peak - and the real link cost is 36.7 MB plus 73.4 MB per slot, not the 1.2 GB an earlier note claimed
type: fact
---

`execution::shared_pass_chunks(tensor_parallel, device)` (execution/text.h) answers "how many prompt
chunks may one shared prefill pass carry": two only where `NINFER_PREFILL_BATCH_STAGED` is on, the model
is dealt across devices, **and** `NINFER_TP_PROMPT_PIECES` allows pieces. `stage_boundary_columns`, the
workspace plan's prefill roots, `prefill_hidden`, `prefill_final_batch`'s precondition and
`Program::prefill_batch_capacity()` all read it, so a wide pass is never offered where the plan cannot
hold it.

**The cost, with the number that was wrong before.** The tensor-partial exchange slot is
`stage_boundary_columns × hidden × 4` = **73,400,320 B** at a 3584-column chunk and hidden 5120 — exactly
one chunk's FP32 partial, as the forward slot (36,700,160 B) is exactly one chunk's residual. The
design note had written 7,340,032 B and concluded that doubling the partial slot cost ~1.2 GB per rank
and was unaffordable; the true doubling is 73.4 → 146.8 MB per slot, and 36.7 → 73.4 MB for the residual
slot. See [[manual-server-probe-recipe]] for why the number was misread.

**Why pieces, then.** Not to save link bytes — the pieces' slot ranges span the whole pass either way,
because kPieces piece ranges must coexist in one slot. Pieces are what keep the **layers** affordable:
the workspace plan reserves one chunk's body per layer, and a piece of a two-chunk pass is narrower than
a chunk (7168 columns / 4 = 1792), while a two-chunk pass that exchanged whole would want twice the
arena per rank. This matters on these cards specifically: they are compute capability **7.5 = Turing**,
where pieces were measured to *lose* to a whole-chunk exchange, so production runs with pieces off and
the fold stays one chunk wide unless `NINFER_TP_PROMPT_PIECES=1` is added to the arm.

**How to apply**:
* An A/B of the two-chunk fold needs `NINFER_PREFILL_BATCH_STAGED=1 NINFER_TP_PROMPT_PIECES=1`; with
  pieces off the scheduler will not fold past one chunk, which is the arm that measured +2.5%.
* Price the sizing change from the startup line `capacity | … | free X` of the on arm against the off
  arm's — that is where the doubled slots and the wider roots actually land (KV pages and free bytes).
* Byte identity between a folded run and the serialized runs holds only for 64-aligned segments: the piece
  step is a multiple of 64 **pass** columns, while the Gated DeltaNet cuts its 64-token chunks from the
  start of the call it is given. A 3584 + 3584 pair is aligned; two lanes of odd remainders are not.
* The pieces' per-segment views (envelope pushed back per segment, state continued from the segment's own
  destination slot) are refused for a segment whose destination slot is negative (a branch block): its
  state lives in per-layer scratch, so the next piece would have nothing to read.

**Related:** [[prefill-is-exclusive-not-saturated]], [[tp-exchange-protocol-floor]],
[[manual-server-probe-recipe]], [[production-t10-instance-launch]]
