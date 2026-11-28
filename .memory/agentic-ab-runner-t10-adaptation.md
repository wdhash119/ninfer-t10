---
name: agentic-ab-runner-t10-adaptation
description: Running bench/agentic_ab on the T10 box needs four fixes the harness does not have by default - a flattened one-line launch script (no exec prefix), an authenticated readiness probe, an authenticated replay client, and value-bearing AB_TREATMENT_EXTRA_FLAGS - and costs about 1.7 GPU-hours per two-arm run with production stopped
type: gotcha
---

`bench/agentic_ab` is the only instrument on this box that reproduces production's traffic shape
(130 requests, 14 actors, 30K-200K prompts, thinking on, tool loops, four file-edit turns), and three
runs failed before one succeeded. Each failure was a T10-vs-Windows-box assumption in `runner.py`:

1. **Launch script.** `parse_bat()` wants one `ninfer-serve` line where token 0 is the command and
   token 1 is the model. `/public/llm/ninfer-qwen3.8-27b.sh` keeps its flags in a bash
   `PARAMS=( ... )` array with comments and `$VAR`s, so parsing gives `no ninfer-serve command line`
   or a garbage model. `tools/bench/flatten_launch_script.py` resolves the array into
   `bench/agentic_ab/launch_t10_prod.sh`. **The flattened line must not start with `exec`** - token 0
   then becomes `exec`, the binary becomes the model, and the serve gets two positionals and exits
   rc=1.
2. **Readiness probe.** `/v1/models` is behind the bearer token whenever the launch line carries
   `--api-key`. The probe sent none, so `start()` returned "serve not ready within 600s" even though
   `serve.log` showed `listening on 127.0.0.1:18081` 44 s after launch. It now authenticates
   (via `http.client`, which is also what the replay client uses).
3. **Replay client.** Same missing header, other side: 262 requests answered `HTTP 401
   invalid_api_key`, the report came out all `n/a`, and `RUN INVALID` was logged. `run_arm()` now
   seeds a module-level `API_KEY` from the arm's own `--api-key` flag (`AB_API_KEY` overrides).
4. **Treatment flags.** `AB_TREATMENT_EXTRA_FLAGS` used to append each token as a *valueless* boolean
   and skip any flag the script already carried, so `--ngram-draft-tokens 15` would have contributed a
   stray `15` and left the script's `0` in place. `apply_extra_flags()` parses `--flag [value]` pairs
   and **overrides** the script's value.

Environment the runner cannot inherit: the launch script's `export`s are lost because the runner execs
the binary itself, so set `NINFER_GGUF_MARLIN=0` (the engine default today) in the caller. Pass
`--ctx 200000` to skip the context-calibration startups. The runner adds
`--use-original-prefix-caching` to both arms even though production does not carry it - identical
between arms, so a delta stays attributed, but the absolute numbers are not production's.

**Why**: each of these fails in a way that looks like a different problem (a serve crash, a 10-minute
startup hang, an engine that "produces no metrics"), and two of them cost a full production-downtime
window before the cause was readable.

**How to apply**: run it as a single monitored sequence that also owns production - stop :8123, wait
for the port *and* for GPU memory under ~2 GB per card, run the arms (`AB_CONTROL_EXE` =
`AB_TREATMENT_EXE` = `build/apps/ninfer-serve` for a flags-only A/B), then `setsid nohup bash
/public/llm/ninfer-qwen3.8-27b.sh >> /public/llm/ninfer-qwen3.8-27b.log &` and health-check 8123.
Budget ~1.7 h of GPU for the two arms at scale 1.0 (workload wall 42 min and 55 min plus two model
loads); a `--arms treatment --scale 0.15` smoke run is ~10 min and catches all four bugs. A report is
written only when a `control` arm shares the run directory. Read the arms with
`profiles/bench/t10-plan-20261127/arm_stats.py`, not just `report.md`.

Related: [[ngram-copy-proposals-off-measured]], [[production-t10-instance-launch]],
[[eval-gpqa-env]]
