---
name: production-t10-instance-launch
description: The production 4xT10 Qwen3.8-27B server on port 8123 runs the repo's own build/apps/ninfer-serve; restart it detached, and note its concurrency ceiling measured 2.4x higher at --max-concurrency 8 (41.2 tok/s per stream, 322 aggregate) than at the old launch line's 2 — 8 is now live
type: gotcha
---

`/public/llm/ninfer-qwen3.8-27b.sh` sets `NINFER_BIN=/public/src/ninfer-t10/build/apps/ninfer-serve`
and `exec`s it, so the live server is the repo build output. The instance found on 2026-11-27
(PID 900315) had fd 0/1/2 on `/dev/pts/0`: its log lived only in an SSH terminal, and closing that
session would kill the server.

Key flags in the launch line (they define the baseline every experiment must match):
`--tensor-parallel --tensor-split 1,1,1,1 --tensor-parallel-prompt-partials int8 --prefill-cublas
--prefill-chunk 4096 --kv-dtype int8 --max-context 262144 --max-concurrency 2 --concurrent-prefill
--decode-rounds-per-prefill 1 --prefill-stall-budget-ms 25 --spec mtp --draft-tokens 3
--adaptive-mtp --mtp-attention-window 4096 --embedding-residency host --vision`,
plus `NINFER_GGUF_MARLIN=0` in the environment. Request log: `/public/llm/qwen3.8-27b-ninfer.jsonl`.
Auth: `/health` is open (use it for liveness after a restart), `/v1/*` needs a bearer token that the
script keeps in `API_KEY` — a keyless curl returns `invalid_api_key`, which means the server is up.

### The concurrency ceiling is not where the launch line says it is (measured 2026-11-27 night)

Same artifact, same flags, only `--max-concurrency` changed (2 rounds each, 8K prompts):
C2 = 67.9 tok/s per stream / **131.5-134.0 aggregate**; **C4 = 62.0 per stream / 245.9-246.4 aggregate**.
So raising C2 -> C4 buys **+84% aggregate for a 9% per-stream cost**, and `--draft-tokens` sweeps do not
close the gap (C4 d1 = 190.0, d2 = 228.3, d3 = 245.9 — more speculative rows per round keep paying on
the MTP path). TTFT was measured afterwards (`profiles/bench/t10-plan-20261127/ttft_under_concurrency.py`,
which streams because the throughput suite never timed a first token): worst lane **1.60 s at C4 vs
0.80 s at C2**, aggregate reproduced independently at 242-245, and burst vs staggered arrivals made no
difference.

### C8 is live (applied 2026-11-28 00:28)

The ladder, same artifact and flags, 2 rounds each (8K prompts): C2 = 67.9 per stream / 131.5-134.0
aggregate; C4 = 62.0 / 245.9-246.4; C6 = 47.7 / 280.9-278.8; **C8 = 41.2 / 322.1-322.0**. Promoted on
the aggregate KPI; the price is per-stream speed (-34% vs C4) and worst-lane TTFT **3.8 s vs 1.6 s**
when all lanes arrive at once (staggered arrivals: 1.57 s).

`--max-concurrency 8` is now the launch line. Rollback is one digit — `.bak-20261128-pre-c8` holds `4`,
`.bak-20261127-pre-c4` holds `2`; all three files are otherwise byte-identical apart from that number
(diff-verified). Facts about the C8 instance: the engine auto-shrinks the KV pool to **701,888 tokens**
(`capacity` line, because the context cache reserves `8 active + 8 cached` device states, `private 16`),
so the per-lane share is 87,736 tokens (C4: 199,040) — four 141K requests still fit together, eight do
not. Free VRAM is 1.55 GiB per card (the pool yields headroom instead of failing), so still **no second
20 GB instance can coexist**; profiling means stopping production or using `build-plan/`. CUDA graph
capture for the C8 batch profiles takes 2.8 s. The engine also prints its own exchange calibration
(`peer-write words to 14.5 KiB (17.2 us)`), which independently confirms the 18 us probe number.
Gate run at C8 against the live instance: fixed NIAH at 8K and 64K, both `ORCHID=493817; COLOR=COBALT`.

### int8 decode partials (applied 2026-11-29 02:37)

`--tensor-parallel-decode-partials int8` now sits next to `--tensor-parallel-prompt-partials int8` in
the launch line; `.bak-20261129-pre-int8partials` is the previous line and rollback is that one switch
plus a restart. It is worth +14.7% aggregate at C8 with AIME26 accuracy unchanged —
[[int8-decode-partials-measured]]. Two verification habits come from it: the engine prints the exchange
route it picked at startup (`int8 partials: peer-write whole to 152 KiB (30.0 us)`), which is the
cheapest proof a restart actually took the new flag, and the launch script passes `--api-key $API_KEY`
(line 29, assignment on line 22), so a spot-check client has to resolve the variable — sending the
literal `$API_KEY` returns 401 and looks like a broken server.

**Why**: an in-place `ninja -C build` silently replaces what the next restart runs, and a terminal-bound
server loses its log on restart — both quietly destroy the comparability of a measurement night.

**How to apply**: build experiments in a separate `build-plan/` tree and point benchmark runners at it;
only promote a binary after it wins. Restart detached — `setsid nohup bash /public/llm/ninfer-qwen3.8-27b.sh
>> /public/llm/ninfer-qwen3.8-27b.log 2>&1 &` (that is what
`profiles/bench/t10-plan-20261127/run_night.py` does in its restore step) — then verify
`GET /health` (open, no auth — the fastest liveness check), `/v1/models`, and the fixed NIAH answer
`ORCHID=493817; COLOR=COBALT`. The served model id is **`Qwen3.8-27B`** (`--model-id` in the script),
not `qwen38-27b` — a wrong id fails with `model_not_found` *after* auth succeeds, which looks like a
broken server but is not.

**Related**: [[prefill-cublas-needs-row-split]], [[dflash2-verify-row-cap]],
[the plan's runbook](../docs/performance/tesla-t10-optimization-plan-2026-11-27.md)

### The artifact moved under the probes (seen 2026-12-01)

`MODEL_PATH` in the launcher is now
`/public/llm/models/qwen/ninfer-qwen3.8-27b/qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer` and
**`/public/llm/models/Qwen3.8-27B` no longer exists**. Probe scripts that hand-rolled the old env-var launch
against that directory now start nothing at all - the server exits on a missing model and, if its output went
to `/dev/null`, leaves no trace. Three consequences for anyone restarting this box:

* **Launch through the launcher, not around it.** It `exec`s `"${@:2}"`, so a probe arm is
  `bash /public/llm/ninfer-qwen3.8-27b.sh dummy --probe-flags` with the probe's `NINFER_*` variables
  exported. The first argument is discarded; everything after it lands in production's argv, which keeps
  flags this file does not own (`--concurrent-prefill`, MTP3, `--prefill-stall-budget-ms 25`) intact instead
  of duplicating a list that drifts.
* **There is no pid file.** The launcher `exec`s, so stop it by the listener's own argv
  (`pgrep -f 'ninfer-serve .*--port 8123'`), and confirm what came up from `ss -ltnp` for the pid plus
  `ps -o lstart,args` for that pid - see [[manual-server-probe-recipe]].
* **The capacity line is the proof of the plan.** Production reads `capacity | KV 701,888 tokens ... free
  1.54 GiB`. With the shared-prefill probe switches on the same artifact it reads **656,960** - the two-chunk
  plan's cost, about 6.4% of the pool - so a one-line grep says whether a restart took the switches.

### The tuned launch script (2026-12-01): one addition, and one switch deliberately left off

`/public/llm/ninfer-qwen3.8-27b-tuned.sh` is the baseline launcher plus **`NINFER_TP_PROMPT_PIECES=1`** and
nothing else, and it takes `start|stop|status|restart` (it starts detached with `setsid`, and proves the
start from the capacity line and the process's own `environ`). Measured at concurrency 2 and 4 with lanes of
one chunk - production as it stands 1,170 / 1,165 columns/s; with pieces **1,391 / 1,359** - and live on the
tuned server a single 8,444-token prompt ran at 1,645 prompt tok/s against the ~1,200 the launcher's own
header records for this artifact.

`NINFER_PREFILL_BATCH_STAGED` is **not** set, on purpose: it is what asks the pool for the two-chunk plan
(701,888 -> 656,960 KV tokens), and the shared pass it buys is unreachable while `--spec mtp` runs
(`prefill batch unit refused: initial_mtp_extent`), so the pool would be paid for nothing. Measured: pieces
alone 1,391 / 1,359, pieces plus staged batch 1,385 / 1,354 - within noise, at 6.4% of the pool. The capacity
line is the check: a tuned start must print **701,888**; `656,960` means the staged switch crept in.

**Expect about 7% run-to-run spread on these throughput numbers.** The same pieces+staged configuration
measured 1,484 / 1,443 in one run and 1,385 / 1,354 in another, hours apart, with the same lanes and the same
argv. A single-arm comparison under ~10% is not a result here; repeat it or interleave the arms in one
process.
