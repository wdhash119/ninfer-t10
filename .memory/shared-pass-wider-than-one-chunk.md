---
name: shared-pass-wider-than-one-chunk
description: A shared prefill pass may carry two chunks only where the prompt exchange is cut into pieces; measured, a two-chunk pass costs 91% of two one-chunk passes (so block AA's ~2x is closed) while the pair still gains 28% because folding deletes the queue between prefills - and one function must answer the pass width everywhere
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

**The fold is arrival-sensitive, and a hold on the last chunk does not fix it.** The second lane has to be
pending at the instant the scheduler picks the first lane's last unit. For a three-chunk lane on the
pieces that instant is about 4.5 s in, and of the arrival delays 4.6 / 5.2 / 5.8 s only 4.6 folded; the
other two let lane B run by itself and cost about a second against the serialized control. Across two runs
the aligned 7,168-column shape folded in 1 round of 6.

`--prefill-fold-hold-ms` (default 0) was built for that and measured a **negative**: 0 holds and 0 folds in
9 rounds at 0 / 150 / 500 ms. The reason is a distinction to keep: the window in which a **queued** request
is waiting for admission is not the window in which a **not-yet-arrived** request would have folded. At the
moment the chunk was picked the queue was empty - the partner either had not arrived or had arrived after
the unit was in flight - and holding cannot wait for a request that does not exist. The option still covers
the shape it was written for (a partner queued behind page-free, membership or the share test); no claim is
made about how often that happens. Covering arrivals needs a rule about the chunk *before* the last one.

**On the configuration production runs now, the blocker is the drafter, and pieces alone are worth +24-27%.**
Measured through the launcher with each arm's listener identified (pid, age, argv, `environ`) and its plan
read from the capacity line: production as it stands 1,170/1,165 columns/s at concurrency 2/4; pieces on
**1,484/1,443 (+26.9% / +23.9%)** with zero shared passes; the hold changed nothing. The reason no shared
pass forms is not arrival timing - `NINFER_PREFILL_BATCH_WHY=1` prints each refusal reason once, and it
printed one: `prefill batch unit refused: initial_mtp_extent`. `prefill_batch_unit` refuses any lane whose
staged prefill carries initial speculative work, and production runs `--spec mtp --draft-tokens 3`, so **the
shared pass and MTP are mutually exclusive as coded**: a batched pass has no way to carry a segment's initial
drafter state. With speculation off the pass does form on the new artifact (one folded pair at level 4, that
batch 12.97 s against its unfolded twin's 14.21 s - the predicted ~9%), so the work is not dead; it needs
per-segment `initial_mtp_extent` continuation, the same shape the pieces already carry for GDN state.
Production takes pieces with MTP3 and leaves the fold off.

**Read the fragility as an artifact of the stagger, not as the feature's limit.** Those arms sent the second
request 4.6 / 5.2 / 5.8 s after the first by hand. In the two-lanes-of-one-chunk arms, where both requests
were submitted together, the fold fired in 6 of 9 rounds, and under load a busy box has partner lanes
pending as its normal state. The open question is therefore aggregate behaviour at concurrency >= 2 - how
often lanes fold when nothing is staged by hand - not whether a 200 ms arrival window can be hit.

**Order a tuning option's checks cheapest-first, and build a control to see the cost.** The first version
asked the Program (`staged_prefills_share`, which calls per staged lane) on every boundary a prefill lane
was runnable. A lone 10,752-column prompt with nothing queued - a control built for exactly that purpose -
went 6,523 ms to 6,665 / 6,739 ms at holds of 150 / 500 ms (+2.1% / +3.3%). Scanning the queue first and
answering `nothing queued` before the Program is touched brought it to 6,541 ms (+0.3%). An option that is
off by default must not tax the path it is off on, and the tax is invisible unless an arm exists to measure
it.

**block AA's ~2x is closed, at the shape that gives the fold its best case.** Two lanes of exactly one
3,584-token chunk: serialized they run two passes, folded one pass of 7,168 columns carries 100% of the
pair's prompt work. Measured (pieces on, serialized and folded rounds inside the same arms): a 3,584-column
pass is 2.08 s = **1,723 columns/s**, the 7,168-column pass is 3.77 s = **1,901 columns/s** - widening a
pass one chunk to two buys **+10.3%**, and a two-chunk pass costs **91% of two one-chunk passes**, not the
~50% an exchange-is-half-the-pass reading needs. The pair still improves a lot - **5.58 s → 4.01 s**
(-28%) and 1,284 → 1,781 prompt tok/s (**+38.7%**) - but the pass-level numbers say where that came from:
a serialized lane waits behind the other lane's pass (B's 2.08 s of work measured 3.30 s), and a fold deletes
that queue as well as shrinking the pass. **The shared pass is a scheduling win first and an efficiency win
second.**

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
