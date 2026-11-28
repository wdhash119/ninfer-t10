---
name: monitor-start-runs-under-sh-dash
description: monitor_start executes its command with /bin/sh, so dash silently fails every
  `[[ … ]]` guard (it parses as a command named `[[`); put multi-step GPU orchestration in a bash
  file and invoke it with bash — four A/B attempts lost because production was never stopped
type: gotcha
---

`monitor_start` hands its `command` string to `/bin/sh`. On this box that is dash, and dash does
not treat `[[ … ]]` as a syntax error: it parses it as a *command named `[[`*, so the guard fails at
run time with `[[: not found`. Inside a `set +e` script that failure is silent and every
`if [[ … ]]` takes the else path. Process substitution (`exec > >(tee …)`) *is* a parse error
(`/bin/sh: 1: Syntax error: redirection unexpected`, exit 2 in 90 ms), and arrays, `(( … ))` and
`local`-style helpers are unavailable or partial.

The damage was invisible because both the failure and the success path printed the same markers.
Four consecutive A/B attempts looked like this: the `stop_prod` guard `if [[ -n $p ]]` failed, so
production on :8123 was never killed; the bench servers then OOM'd at `loading weights` against
production's 14.3 + 12.6x3 GiB; and the monitor still ended with `PDONE=0` because the restore
loop's own `[[ $code == 200 ]]` test also failed, fell out of the loop, and the `echo` ran
unconditionally. `curl` said 200 the whole time because the *original* production instance had been
serving untouched (PID unchanged, start time unchanged).

**Why**: a monitor that reports success from an unconditional echo, plus a shell that fails guards
without stopping, produces a green run that measured nothing. The only durable evidence was on
disk (`serve.log` OOM lines, the unchanged PID in `ps -o lstart`).

**How to apply**:
- Any monitor command with more than a single pipeline goes into a file with a `#!/usr/bin/env bash`
  shebang and is started as `bash /tmp/foo.sh`; keep `[[ ]]`, arrays and `(( ))` inside that file.
- If the monitor command itself must be inline, write POSIX `sh`: `if [ -n "$p" ]; then …`.
- Verify a *stop* by state, not by the marker: the PID must be gone (`ps -o lstart`) and
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader` must be empty — a process exiting does
  not mean the GPU memory is released yet, and a server started inside that window OOMs at weight
  load.
- Verify a *restart* by a changed PID, not by `/health` alone: a healthy old instance answers and
  makes a failed restart look like a successful one.
- `PORT` is set by the harness (it pointed at pi-web's own 30141), so a bench script must not use
  `${PORT:-…}` — this script uses `BENCH_PORT`.

**Related**: [[production-t10-instance-launch]], [[agentic-ab-runner-t10-adaptation]],
[[c8-decode-is-gpu-bound-not-launch-bound]]
