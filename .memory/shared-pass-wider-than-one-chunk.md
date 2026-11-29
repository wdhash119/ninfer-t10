---
name: shared-pass-wider-than-one-chunk
description: A shared prefill pass may carry two chunks only where the prompt exchange is cut into pieces - measured at +21.8% prompt throughput and text-identical, for 5.2% of the KV pool - and one function must answer the pass width everywhere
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

**Measured on 2026-11-29, four arms, two lanes (a two-chunk prompt and a one-chunk prompt 1.2 s behind).**
With both switches the fold fired in every round and the pair's elapsed fell **17.8%** with 240-token
answers (**11.8%** with 12-token ones), prompt throughput rose **21.8%** (1,400 to 1,705 tok/s) against the
serialized-with-pieces control, against the +2.5% the one-chunk fold moved. Greedy `temperature 0` answers
were byte-identical to the control - including a needle named 900 characters before the prompt's end, on
the lane that started at pass column 1,788, which is not 64-aligned. With the shared pass on and pieces
refused, nothing folds at these widths and the arm just pays the pieces loss. The two-chunk plan keeps
869,120 KV tokens where the rest keep 916,928: **47,808 tokens, 5.2% per card**. Read
[[manual-server-probe-recipe]] for how to tell a fold from a lagging counter.

**One function answers the width, everywhere.** The unit cap, the execution guard, `stage_boundary_columns
`, the workspace roots and `prefill_batch_capacity` all call `shared_pass_chunks()`. They used to
re-derive it from the probe switch, and with the switch on and pieces refused they offered a 9,708-column
pass into a one-chunk plan: the guard threw, the worker died, and the message carried no numbers. The
engine's fold loop depends on that agreement too - it folds while `columns < capacity` adding whole units,
so an unit larger than the capacity grows the pass by unsigned subtraction.

**Measured at the aligned width too, where identity is owed rather than lucky.** A = 10,752 prompt tokens
(three full chunks) and B = 3,584 (one) makes both lanes' shared units exactly 3,584, so the folded pass is
exactly 7,168 columns with every segment start and piece edge on a multiple of 64. It fired, and both lanes
returned the serialized control's sha and the right needle answer. What that run also settled is what the
fold is *worth*: it removes one pass from however many the pair would run - one of three (8,956 + 4,392)
bought +21.8%, one of four (10,752 + 3,584) bought +7.0%. The width is not the lever; the share is.

**The fold is arrival-sensitive, which is a scheduler problem, not a probe problem.** The second lane has to
be pending at the instant the scheduler picks the first lane's last unit. For a three-chunk lane on the
pieces that instant is about 4.5 s in, and of the arrival delays 4.6 / 5.2 / 5.8 s only 4.6 folded; the
other two let lane B run by itself and cost about a second against the serialized control. Production
arrivals will not hit a 200 ms window, so an always-on fold needs the engine to hold a lane back while a
partner is reachable.

**How to apply**:
* An A/B of the two-chunk fold needs `NINFER_PREFILL_BATCH_STAGED=1 NINFER_TP_PROMPT_PIECES=1`; with
  pieces off the scheduler will not fold past one chunk, which is the arm that measured +2.5%.
* Price the sizing change from the startup line `capacity | … | free X` of the on arm against the off
  arm's — that is where the doubled slots and the wider roots actually land (KV pages and free bytes).
* Byte identity was measured at both shapes: an unaligned one (a segment starting at pass column 1,788) and
  the aligned one the rule asks for (3,584 + 3,584). Neither differed from the serialized run, so the
  alignment rule below is a bound on what may differ, not a cost that was seen: the piece step is a
  multiple of 64 **pass** columns, while the Gated DeltaNet cuts its 64-token chunks from the start of the
  call it is given.
* The pieces' per-segment views (envelope pushed back per segment, state continued from the segment's own
  destination slot) are refused for a segment whose destination slot is negative (a branch block): its
  state lives in per-layer scratch, so the next piece would have nothing to read.

**Related:** [[prefill-is-exclusive-not-saturated]], [[tp-exchange-protocol-floor]],
[[manual-server-probe-recipe]], [[production-t10-instance-launch]]
