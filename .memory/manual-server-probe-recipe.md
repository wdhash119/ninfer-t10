---
name: manual-server-probe-recipe
description: Recipe for a hand-rolled ninfer-serve probe on the T10 box (stop production, wait for GPU memory not just compute-apps, warm up before timing, read /v1/load counters, restore production) plus the ways this has gone wrong, including reading a thrown message from a truncated client echo
type: feedback
---

When the harness cannot answer a question (a counter it never reads, a code path it never reaches),
start a server yourself with an arm's recorded `command.json` argv and query the server while it is
alive. Useful endpoints: **`/v1/load`** and **`/stats`** (no separate admin port; the api key works as
`Authorization: Bearer ...`). `/v1/load` carries `counters.shared_prefill_passes`,
`shared_prefill_requests`, `computed_prefill_tokens`, `reused_prompt_tokens` — enough to tell "the path
never ran" from "it ran and gained nothing".

**Why:** today three probes in a row produced nothing, each for a different silent reason, and each cost
a production stop/start cycle (~10 min). The recipe below is what finally worked.

**How to apply — the order matters:**
1. Stop `:8123`, then **wait for GPU memory, not process exit**: `nvidia-smi --query-compute-apps=pid`
   returning empty is *not* enough — the memory has not been released yet, and starting inside that
   window fails with `minimum Engine runtime reservation requires ... only ... bytes are available`.
   Poll `nvidia-smi --query-gpu=memory.used` down, or sleep ~10 s after compute-apps empties. This bit
   twice in one day.
2. Start the arm's exact argv, but **append the overrides inside the command file**, not on the shell
   command: `sh cmd.txt --port N` passes them as `"$@"` to a script that never reads them, so the flags
   vanish silently (a probe server kept listening on the recorded 18080 while every request hit a
   closed 18099).
3. Readiness: poll `/health` for HTTP 200, not for "curl succeeded".
4. **Send a warmup request before timing anything.** The first real request pays CUDA graph capture and
   the route self-test: two 1.5K-token prompts took 4.5 minutes on a cold server and 1.3 s warm.
5. Read the counters into a **file**, not only stdout: monitor stdout is matched on a sentinel and is not
   fully retained, so a printed answer can be lost while the run itself succeeded. Twice today a monitor
   was dropped at a context-compaction boundary and its whole output with it — so `bash run.sh 2>&1 |
   tee /tmp/result.txt`, and if a monitor ends suspiciously fast, check `ps` for the run's processes
   before believing it finished.
6. Kill the server, wait for GPU memory again, then restore production
   (`setsid nohup bash /public/llm/ninfer-qwen3.8-27b.sh >> .../ninfer-qwen3.8-27b.log &`) and poll
   `/health` to 200 before declaring success.
7. **A flag the server rejects costs the whole health timeout (240 s), silently.** `--spec none` is
   incompatible with the launch script's `--mtp-attention-window` (`requires --spec mtp ...`) and
   `--max-private-continuations 0` is refused because the private-continuation catalog must cover every
   active request (`--max-concurrency`). Both print either a usage block or
   `startup failed | starting engine` + the reason. When `/health` never reaches 200, grep the log for
   `ninfer-serve:` / `startup failed` before waiting; check `build/apps/ninfer-serve --help` for a flag's
   spelling and companions before launching an arm.
8. **API details that wasted probes:** the request body's `model` must be the served id (`/v1/models`
   → `Qwen3.8-27B`) — an unknown model returns **404**, not 400, and looks like a missing route (both
   `/v1/completions` and `/v1/chat/completions` exist). The load counters are nested: `/v1/load` keeps
   them under `counters.` (`shared_prefill_passes`, `computed_prefill_tokens`, `reused_prompt_tokens`),
   and per-request numbers are already in the response: `timings.prompt_ms`,
   `usage.prompt_tokens_details.cached_tokens`. Poll `/v1/load` **during** a concurrent phase (a
   between-phases sample cannot show whether two lanes were ever in prefill at once).
9. **Read a thrown message from the server log, not from the client echo.** The probe client prints
   `r.text[:200]`, and a sizing message is longer than that: the fold probe's
   `partial 104202240 bytes, slot 7340032` is the *head* of `73400320`, and the design note built a
   "14x short, therefore unaffordable" conclusion out of the cut-off digit. The whole line is in the
   instance's log — `grep -o "exceeds its links[^\"]*" /public/llm/ninfer-qwen3.8-27b.log` — and a
   running instance's log path is `/proc/<pid>/fd/1`.
10. **A fold that fired is a counter difference between rounds, not a counter read at the end.** One read
    after the last round reported `shared_prefill_passes: 1` for an arm whose three rounds each folded —
    the counters lag. Snapshot `/v1/load` before and after every round and print the delta beside that
    round's timings, or the run cannot tell a fold from its absence.
11. **A text-identity gate needs something only the prompt can answer.** Prompts made of repeated filler
    invite a continuation of the filler, so every completion in the run shares one sha and the identity
    check passes whichever way the engine cut the pass. Hide a needle in the prompt — a named ship a few
    hundred columns before the end — and ask for it at the end, greedy with `temperature 0`. And do not
    build a probe prompt by repeating *one block*: the context cache finds matches inside it, every unit
    comes back `rewrite_frontier`, and the fold under test never fires at all.
12. **For a fold, the arrival delay is part of the fixture, not noise.** The partner must be pending when
    the scheduler picks the first lane's last unit, so compute that instant from the lane's own chunk cost
    (a 3,584-column chunk is ~2.2 s with the pieces on a T10) and sweep the delay across it. A probe that
    reports "the fold did not fire" after one delay measured the delay, not the feature.
13. **Size a probe prompt against the server, never against an estimate.** `usage.prompt_tokens` from a
    `max_tokens=1` request is the only token count that matters, and the filler's cost per repeat has to be
    measured too: one filler repeat here is ~28 tokens and one leading digit is ~2, so a calibration that
    assumes one token per digit oscillates past its target forever. Fit both slopes from two or three
    measurements, enumerate the candidates, verify each with a request. And build per-round prompts from a
    *copy* of the calibrated template - rewriting the template in place made round 2 substitute into round
    1's text, find nothing, and silently re-run round 1's needle.
14. **A guard that throws takes the worker with it**, and the arm then looks like an empty or slow run
    rather than a broken one. When an arm returns nothing while the server stayed up, grep its log window
    for `worker crash` before believing any number from it.

**Related:** [[production-t10-instance-launch]], [[monitor-start-runs-under-sh-dash]],
[[prefill-is-exclusive-not-saturated]], [[agentic-ab-runner-t10-adaptation]],
[[shared-pass-wider-than-one-chunk]]

**Verify the listener's identity, not just `health=200`.** A probe run of three arms measured the live
production server three times: the pid file was stale, `stop_server` killed a process that did not exist, and
`wait_health` saw the port answering immediately and called it a successful restart. The tell was
`health=200 after 0s` - a cold start on this box takes ~45 s. A restart is only proven by the listener's
command line and start time (`ss -ltnp` for the pid, `ps -o lstart,args` against what the arm intended), and
a probe server that cannot bind the port exits without leaving anything in the arm's log. Related: read the
port as free (`curl` returning `000`) before launching, and never send a restart's output to `/dev/null` -
one died inside a minute and took its reason with it.

**The launcher is the config, and it passes flags through.** `/public/llm/ninfer-qwen3.8-27b.sh` now holds
production's whole configuration as CLI flags and no longer matches the env-var launch that probe scripts used
to hand-roll; `models/Qwen3.8-27B` is gone, replaced by
`/public/llm/models/qwen/ninfer-qwen3.8-27b/qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer` with
`--prefill-chunk 4096`, `--max-concurrency 8`, `--concurrent-prefill`, `--prefill-stall-budget-ms 25` and
MTP3. It `exec`s with `"${@:2}"` appended, so an arm is `bash launcher.sh dummy --probe-flags` with probe env
exported - which keeps every production flag intact instead of duplicating a list that drifts. It manages no
pid file, so stop by matching the listener's own command line.

**`prefill batch | one-pass route off` is not about tensor-parallel pieces.** That line prints
`service.batches_prefill()` - whether a whole prompt fits one pass. Pieces have no startup line at all; the
decision is `tensor_parallel_prompt_pieces_enabled()` in `execution/text.cpp`, which is
`NINFER_TP_PROMPT_PIECES` if set and otherwise the device tier. Reading "route off" as "pieces refused" sent
a probe chasing a refusal that had not happened.
