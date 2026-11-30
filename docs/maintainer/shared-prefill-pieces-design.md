# Sharing one prefill pass across requests: the pieces work

Status: **measured, and it works.** A folded pass carrying two lanes' prompts - 6,180 columns, 1.72
chunks - ran on the production 4xTesla T10 instance with the pieces forced on, answered a needle question
identically to the serialized runs, cut the pair's elapsed **17.8%** and raised prompt throughput
**21.8%**, for 5.2% of the KV pool. The ~2x of block AA is still not on the table on this box, and the
reason is in 实测 rather than in the plan. Written 2026-11-29 after measuring, on that instance, what a
shared prefill pass costs and where it stops; the same evening the code landed, ran the four-arm probe
below, and two numbers in the first draft turned out to be wrong. Numbers and refusals are measured there
unless marked *read from code*.

## What is already true (measured)

* Folding two requests into one prefill pass **runs on this tensor-parallel-dealt model and is correct**:
  unfolded and folded runs produced byte-identical text (six runs, same sha), with
  `shared_prefill_passes: 1 / shared_prefill_requests: 2` in every staggered round.
* At the merge width the links accept today the win is small: **+2.5%** for the pair's elapsed,
  **+5%** for the late lane's TTFT, and **−12%** for the lane that was already running. The fold's shape is:
  the late lane skips a whole pass, the running lane waits for the combined pass. That number is what one
  chunk of merge buys; the wider pass the pieces open (实测, below) is several times it.
* The block-AA ceiling (two concurrent 128K prefills buy 1x while a single prefill runs at ~19% of
  tensor-core peak, so ~2x is on the table) has **not** been reached, and at this merge width it could not
  be: what was measured is +21.8% at 1.72 chunks (实测).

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

## 实测 / Measured on the 2026-11-29 box

**The fold works and it is worth several times the +2.5%.** Four arms against the same two requests - a
two-chunk lane first, a one-chunk lane 1.2 s behind it, `--no-prefix-reuse --spec none`, no production
traffic - in `/tmp/probe_fold_text_arms.sh` and `/tmp/probe_fold_4arm.sh`. Whether a round folded is read
from the server's own `/v1/load` `shared_prefill_passes` counter, as a delta between rounds and never from
the client: a single read at the end of a run lags and undercounts, as the first 12-token run's did. With
per-round reads the fold fired in every round of every fold arm.

| answers | arm | pair elapsed | prompt tokens/s |
|---|---|---|---|
| 12 tokens | `off` - nothing on | 10.80 s | 1,230 |
| | `pieces` - serialized control | 8.62 s | 1,540 |
| | `fold1` - shared pass, one chunk | 10.84 s | 1,225 |
| | `fold2` - shared pass, two chunks, in pieces | **7.60 s** | **1,806** |
| 240 tokens | `pieces` - serialized control | 9.53 s | 1,400 |
| | `fold2` | **7.83 s** | **1,705** |

Against its own serialized control, `fold2` cut the pair's elapsed **11.8%** with short answers and
**17.8%** with long ones, and raised prompt throughput **17.3%** and **21.8%** - against the 2.5% the
1,792-column fold moved. The folded pass carried 6,180 columns: the long lane's last chunk of 1,788 plus
the short lane's whole 4,392-token prompt, 1.72 chunks. That is short of the 7,168 the acceptance named,
and the acceptance is still met - the criterion was "materially more than +2.5%", and this probe shape can
fold only one of the five chunks the pair computes, so its ceiling is nearer +40% than +100% even if a
folded pass cost exactly one chunk. The ~2x reading of block AA counted the prompt exchange alone, which
is the part pieces remove; it never applied to a whole prefill, and the ~2x line for block AA stays
unproven rather than disproven.

`fold1` is the arm that says what the pieces are worth here: shared pass on, pieces refused by the compute
gate, so at these widths neither lane's unit fits a chunk and nothing can fold. It costs the pieces away -
the long lane's prefill 10.78 s against 8.10 s with them - and buys nothing in exchange. On this box the
shared pass is worth having *only* together with the pieces.

Text identity holds at a width this deployment had never run, and the test could have failed. Every
prompt now hides a needle - `The ship named Zephyr-107 crossed at dawn ...` about 900 characters before
the end - and asks for it at the end, greedy with `temperature 0`, 240 tokens answered. The serialized
control and the folded pass returned the same sha for both lanes in all three rounds (`52a6c4df7dde`,
`dfc3df7d594f`, `2b123a750f5e`) and each round named its own ship (`Zephyr-107`, `-114`, `-121`). The
short lane's 4,392 columns rode one folded pass where serialized it is two passes of 3,584 and 808, and it
began at pass column 1,788, which is not a multiple of 64 - so the chunk-offset worry above is real but did
not show here, and the causal envelopes, the per-segment position indices and the recurrent-state handover
across piece boundaries all held. An earlier identity run had used prompts whose
greedy continuation was the repeated filler itself, so all six completions shared one sha and proved
almost nothing; if a future gate reuses this probe, keep the needle.

The cost, read off the same startup line: the two-chunk plan keeps **869,120 KV tokens** where every
other arm keeps 916,928 - **47,808 tokens, 5.2%**, on every card - because the residual, control and
partial boundary slots are sized for the widest pass the plan can be offered. A box running the fold pays
that in cache capacity. It does not have to decide here: the pieces gate refuses at compute capability
7.5, so `fold2` ran only with `NINFER_TP_PROMPT_PIECES=1` forced, and production keeps its 916,928 tokens
and its 1.02 GiB free. On an sm_80 box, where the gate passes on its own, pieces plus the shared pass is
the route.

Two engine-side findings, both fixed in `program/prefill.cpp`. The unit cap and the pass guard used to
re-derive the width from the probe switch (`2U * prefill_chunk`) instead of asking the plan, so with the
switch on and the pieces refused they offered a 9,708-column pass into a one-chunk plan and the execution
guard threw `batched prefill exceeds one prefill chunk`, which took the worker with it and printed no
numbers at all - that is what the first `fold1` arm hit. Both sites now call
`execution::shared_pass_chunks()`, the same function that sizes the boundary links and the arena, and the
engine's fold loop relies on that single answer: it folds while `columns < capacity` and adds a whole unit
at a time, so a unit larger than the capacity would have grown the pass by unsigned subtraction.
Refusals and thrown widths now name the lane, the tokens, and the limit. One probe caveat for the next
run: a prompt built by repeating one block trips the context cache's rewrite frontiers and every unit is
refused (`rewrite_frontier`, now printed with the frontier's position), so use the prose filler the probes
already carry.

### 对齐 / The aligned width the acceptance named, measured the same evening

The arms above folded an odd remainder (1,788 + 4,392), so the second segment began at pass column 1,788 -
not a multiple of 64 - and its identity with the serialized run, while real, was not something the code
owed. What the alignment rule actually asks for is multiples of 64, not an exact token count, so
`/tmp/probe_fold_aligned.py` sizes its prompts against the server (a `max_tokens=1` request whose
`usage.prompt_tokens` is read back) to the largest 64-divisible count that fits: **A = 10,752 prompt tokens
(= three full chunks), B = 3,584 (= one)**. A's last unit and B's unit are then both 3,584, so the folded
pass is **exactly 7,168 columns** - segments starting at pass columns 0 and 3,584, piece edges at 1,792,
3,584 and 5,376, every boundary a multiple of 64.

It fired, and both lanes came back with the serialized control's sha (`52a6c4df7dde`) and the right ship
(`Zephyr-107`). So the byte-identity claim now rests on the shape where it is owed, not on a lucky
remainder.

The win at that width was smaller, and the reason is arithmetic rather than disappointing: a pair of 10,752
+ 3,584 computes four chunks of prompt and can fold one of them, where the 8,956 + 4,392 pair computes
three and folds one.

| pair | chunks computed | folded | folded pass | pair elapsed vs control | prompt tok/s vs control |
|---|---|---|---|---|---|
| 10,752 + 3,584 | 4 | 1 | 7,168 | 9.53 s against 10.20 s: **−6.6%** | 1,505 against 1,406: **+7.0%** |
| 8,956 + 4,392 | 3 | 1 | 6,180 | 7.83 s against 9.53 s: **−17.8%** | 1,705 against 1,400: **+21.8%** |

Read the two rows together and the fold's value is `a share of the passes the pair would otherwise run`,
not a fixed percentage and not a function of the pass width: the wider fold bought *less* here because it
covered a smaller share. Block AA's ~2x would need every pass of both requests inside one pass, which on a
two-chunk-per-pass plan means two lanes of one chunk each - measured in the last section of this note,
where it closes the ~2x question and turns up a pair win of a different origin.

One fragility to know before this goes near production traffic: the fold needs the second lane pending at
the moment the scheduler selects the first lane's last unit. With a three-chunk lane on the pieces, that
moment sits about 4.5 s into its prefill, and of the delays tried (4.6, 5.2, 5.8 s) only the first folded -
at 5.2 s and 5.8 s lane B arrived after A's final unit had been picked and ran by itself, which cost about
1 s against the serialized control rather than saving anything. The obvious remedy - hold the lane back
until a partner is reachable - was then built, measured, and never fired (等待 below). Read together with
the simultaneous-arrival arms at the end of this note, what these staggered arms actually measured was their
own stagger.

### 等待 / A hold on the last chunk: what it bought, and what it did not

The fragility above was attacked with `--prefill-fold-hold-ms N` (default `0`): a prompt's last chunk, if
a **queued** request's whole prompt fits the room the chunk leaves in one shared pass, waits up to N ms for
that request to be admitted instead of running alone. The window is the one admission already uses -
`staged_prefills_share()` in `runtime/engine/engine_core.h`, true only while every staged prefill is down to
a shareable last chunk - and the loop's existing millisecond wait is the sleep, so no timer or new thread
appears. `prefill_fold_holds` in `/v1/load` counts a held chunk once, so a probe can tell held from folded.

It did not fire. Three arms (0 / 150 / 500 ms), the three-chunk lane and the one-chunk lane arriving at
4.6 / 5.2 / 5.8 s: **0 folds and 0 holds in 9 rounds.** The reason is a distinction worth writing down: the
window in which a *queued* request is waiting for admission is not the window in which a *not yet arrived*
request would have folded. At the moment A's last chunk was picked, `pending_` was empty - B had not
arrived yet (4.6 s) or had arrived after the chunk was already in flight (5.2 s, 5.8 s). Nothing was
queued, so there was nothing for the hold to wait for, and holding longer cannot help a request that does
not exist yet. The mechanism is still correct for the case it covers - a partner queued behind page-free,
membership or the share test while the chunk is runnable - which is a real production shape, but this probe
does not construct it, and no claim is made about its size.

Covering the case the probe *did* construct needs a rule about the chunk before the last one - run less of
A so that a partner can still join what remains - not a rule about waiting at the last one. Untested.

The hold's cost, and a fix found by measuring it. The first version asked the Program (`staged_prefills_share`,
which calls into the Program per staged lane) on every boundary a prefill lane was runnable, and the cost
showed on the control built for exactly that purpose - a prompt with nothing queued behind it, 10,752
columns:

| arm | lone prompt |
|---|---|
| hold off (`0`) | 6,523 ms |
| hold 150 / 500, Program asked first | 6,665 / 6,739 ms (+2.1% / +3.3%) |
| hold 500, cheap queued-request test first | 6,541 ms (+0.3%) |

A tuning option must not tax the path it is off on, so the checks are now ordered cheapest-first: the
queue is scanned under `queue_mutex_` and the common `nothing queued` answer returns before the Program is
touched. Recorded because the version that was wrong looked free: the cost was invisible unless a control
arm was built to see it, and the fold itself never fired to pay for it.

### block AA 的形状 / Two lanes of one chunk each: the ~2x reading, measured and closed

Everything above folded a *fraction* of a pair's work, so its win tracked that share. This is the shape the
block-AA argument actually counts on: both lanes are exactly one 3,584-token chunk, so serialized the pair
runs **two passes** and folded it runs **one pass of 7,168 columns that computes everything either lane has
to compute** - the folded pass carries 100% of the pair's prompt work, segments at pass columns 0 and 3,584,
piece edges at 1,792 / 3,584 / 5,376, every boundary 64-aligned. `/tmp/probe_pair_onechunk.py` alternates,
inside one arm, a serialized round (B two seconds behind, nothing can fold) with a simultaneous one (both
submitted together), so both sides of the comparison share a process and a warm state.

3,584 columns per lane, pieces on, three arms (hold 0 / 150 / 500 ms), six rounds each:

| | pair elapsed | prompt tok/s | one lane's prefill |
|---|---|---|---|
| serialized (folded = 0, 9 of 18 rounds) | 5.57 - 5.59 s | 1,279 - 1,288 | 2.08 - 2.11 s |
| folded (7,168 columns, 6 of 18 rounds) | **4.01 - 4.04 s** | **1,776 - 1,786** | 3.83 - 3.86 s both lanes |

Pair elapsed **-28%**, prompt throughput **+38.7%**. The two lanes' prefill times are identical in a folded
round (3.83 s and 3.84 s), which is what one shared pass looks like from the client side.

**The ~2x is dead, and the pass-level numbers are the execution.** A 3,584-column pass runs at
2.08 s = 1,723 columns/s; the 7,168-column pass at 3.77 s = 1,901 columns/s. Widening a pass from one chunk
to two therefore buys **+10.3% throughput**, and a two-chunk pass costs **91% of two one-chunk passes**,
not the ~50% the exchange argument needs. The prompt exchange is not half a prefill on this hardware; it
never was, and the pieces have now been measured at both ends - they are what makes a wider pass *possible*
and they are not what makes one *cheap*.

Which raises the question of where a 28% pair win comes from if the pass itself only got 10% cheaper. The
answer is in the serialized row: lane B's prefill is 3.30 s for a 2.08 s of work, because a prefill pass
does not overlap another one - B waited behind A's pass before starting its own. Two chunk-sized prefills
serialized cost 2 passes **plus the queue between them**; folded they cost one pass and no queue. Roughly
a tenth of the win is the cheaper pass and the rest is the queueing that disappears, so the fold is a
scheduling win first and an efficiency win second.

That also reframes the arrival fragility recorded above. It came from staggering the two requests by hand.
Under load the scheduler has other lanes pending already, and a lane picked for a last chunk folds whenever
a partner's unit fits the room - which is the ordinary state of a busy box, not a coincidence. What this
run does not show, and what decides whether any of it reaches production, is the aggregate under
concurrency: 18 rounds contained 6 folds, all of them from requests submitted together, so a burst of
chunk-sized prefills should fold often and a trickle never. That has not been measured.

## 现场变动 / What this note's numbers were measured on

Production moved while these arms were being run: the artifact is now
`qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer`, configured through CLI flags in `/public/llm/ninfer-qwen3.8-27b.sh`
at `--prefill-chunk 4096`, `--max-concurrency 8`, `--concurrent-prefill`, `--prefill-stall-budget-ms 25` and
MTP3. Every width above - 3,584-token lanes, 7,168-column passes - belongs to the previous artifact at chunk
3,584 with exclusive prefill, and a two-chunk pass on the current configuration is 8,192 columns. Whether
`--concurrent-prefill` and a batched pass coexist has not been tested: the pieces work assumes a prefill pass
owns the device, and production now overlaps prefill with decode on purpose.

One figure did carry over. With the probe switches on the new artifact the pool read **656,960 KV tokens**,
against **701,888** with them off - the two-chunk plan costs about 6.4% of the pool there as well.

## 并发 / At concurrency, on the configuration production runs now

Three arms, launched through `/public/llm/ninfer-qwen3.8-27b.sh` so production's own argv stays intact
(`--prefill-chunk 4096`, `--max-concurrency 8`, `--concurrent-prefill`, MTP3), each arm's listener identified
by pid, age, command line and `environ`, and its plan read back from the capacity line. Lanes are one chunk
of prompt each - 4,032 tokens, so a pair is 8,064 columns inside the 8,192-column pass - submitted together,
and every lane asks after its own ship. `/tmp/probe_concur2_arms.sh`, `/tmp/probe_concur2*.run.log`.

| arm | level 2 | level 4 | shared passes | KV tokens |
|---|---|---|---|---|
| production as it stands | 1,170 columns/s | 1,165 | 0 of 6 | 701,888 |
| pieces on, no fold | **1,484** (+26.9%) | **1,443** (+23.9%) | 0 of 6 | 656,960 |
| pieces on, hold 500 ms | 1,479 | 1,435 | 0 of 6 | 656,960 |

**The pieces are worth a quarter of the box's prefill throughput at concurrency 2 and 4, with no help from
the shared pass.** That is the production-relevant number, and it arrives exactly as the single-prompt
measurement predicted - the piece schedule is a prefill speedup on its own, and the wide pass is a separate
feature that has to be earned separately. The hold changed nothing (it never engaged), and the two-chunk plan
still costs the pool: 656,960 against 701,888.

**Why the shared pass does not form here, from the engine's own mouth.** `NINFER_PREFILL_BATCH_WHY=1` prints
each refusal reason once, and with production's argv it printed exactly one:

```text
prefill batch unit refused: initial_mtp_extent
```

`ProgramImpl::prefill_batch_unit` refuses a lane whose staged prefill carries initial speculative work, and
production runs `--spec mtp --draft-tokens 3`. So the shared pass and MTP are mutually exclusive as coded -
not by a policy choice at the scheduler, but because a batched pass has no way to carry a segment's initial
drafter state. Nothing in the arrival timing above mattered, because nothing was ever eligible.

Turn speculation off (`--spec none --no-adaptive-mtp --mtp-attention-window 0 --draft-tokens 0` - the engine
rejects `--spec none` while the other MTP flags remain, correctly: they would describe a backend that is
gone) and the pass forms: at level 4 a pair folded, and that batch took **12.97 s against 14.21 s** for its
unfolded twin, about the 9-10% the pass-level arithmetic predicts. At level 2 the pair still did not fold -
this arm ran with hold 0, and a lane's only unit is picked within a scheduler tick of its admission, so a
few milliseconds of admission skew is enough to miss the partner. Two batches is too few to put a rate on
that; what it does establish is that the mechanism is alive on the new artifact, and that the reason it is
dark in production is the drafter, not the arrival pattern.

**What production can take today**: pieces with MTP3 (a quarter more prefill), shared pass off. Reconciling
the two means teaching a batched pass to carry `initial_mtp_extent` per segment - the same per-segment
continuation the pieces already carry for Gated DeltaNet state - and until then a fold has to be measured
against a box without speculation, where decode is slower and the wall-clock numbers are not comparable to
production's.
