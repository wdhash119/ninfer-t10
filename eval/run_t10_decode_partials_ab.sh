#!/usr/bin/env bash
# Accuracy A/B for --tensor-parallel-decode-partials on the production Qwen3.8-27B launch.
#
# Block P of profiles/bench/t10-plan-20261127/run_night.py priced the throughput side of
# shipping a decode round's tensor-parallel partials rounded (+14% at C8, 2 rounds). This
# measures the side that gate cannot see: the flag changes the tensor every tensor-parallel row
# sums, so a generation can take a different branch. Acceptance dropped from 62% to 60%, which
# is a warning, not a verdict - only task scores say whether the divergences cost correctness.
#
# The server is started with the production flag list (bench/agentic_ab/launch_t10_prod.sh,
# flattened from /public/llm/ninfer-qwen3.8-27b.sh) and with the production script's exported
# environment, which the flattened line drops: notably NINFER_GGUF_MARLIN=0, so this run sees the
# same kernels production sees.
#
#   ARMS='fp32;int8|--tensor-parallel-decode-partials int8' SUITES=aime26 \
#       bash eval/run_t10_decode_partials_ab.sh
#
# Arms are separated by ';' and an arm is "<label>[|<extra ninfer-serve flags>]" - a bare label
# is a control. '|' cannot separate the arms themselves: IFS splitting would eat it before the
# label split sees it. PORT is a harness variable, so this script uses BENCH_PORT.
# Prints one "ARM <name>-<suite> eval_rc=<rc>" line per arm, the job scores beside it, and
# DONE=<0 if every arm ran, 1 otherwise>. Production is stopped and restored by the caller, which
# owns the GPUs for the duration.
# `ninfer-perplexity` is deliberately not used: its scoring passes are prefill-phase forwards,
# which exchange with --tensor-parallel-prompt-partials, so it would report identical numbers for
# both arms while measuring nothing about this flag.

set -euo pipefail

REPO=/public/src/ninfer-t10
BENCH_PORT="${BENCH_PORT:-18081}"
# The model id comes from the production launch line (--model-id Qwen3.8-27B); the eval config
# has to name the same id, so the two files are paired.
CONFIG=eval/configs/t10-decode-partials-ab.yaml
EVAL_PY="$REPO/eval/.venv/bin/python"
OUTDIR="${OUTDIR:-$REPO/profiles/bench/t10-plan-20261127/eval-partials-ab}"
SUITES="${SUITES:-aime26}"
failed=0
# Arms are "<label>|<extra ninfer-serve flags>", separated by ';'.
ARMS="${ARMS:-fp32;int8|--tensor-parallel-decode-partials int8}"
mkdir -p "$OUTDIR"

# The production launch script exports these; the flattened bench copy keeps only the command.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
       NINFER_GGUF_MARLIN=0 PYTHONUNBUFFERED=1

if curl -fsS --max-time 2 "http://127.0.0.1:$BENCH_PORT/health" >/dev/null 2>&1; then
    echo "port $BENCH_PORT is already serving; refusing to share it" >&2
    exit 1
fi

for suite in $SUITES; do
  IFS=';' read -ra arm_arms <<<"$ARMS"
  for arm in "${arm_arms[@]}"; do
    # An arm with no '|' is the control and carries no flags; ${arm#*|} would leave the label
    # behind, and a stray bare word becomes a second positional, which ninfer-serve answers
    # with its usage text.
    if [[ "$arm" == *"|"* ]]; then
        name="${arm%%|*}"; extra="${arm#*|}"
    else
        name="$arm"; extra=""
    fi
    armdir="$OUTDIR/${name}-${suite}"
    mkdir -p "$armdir"
    # The launch line is found by content, not by a fixed offset: the flattened file carries
    # header comments, and bench/agentic_ab/runner.py's parse_bat matches on the same marker.
    prod_line=$(grep -i 'ninfer-serve' "$REPO/bench/agentic_ab/launch_t10_prod.sh" | grep -v '^[[:space:]]*#' | tail -1)
    # shellcheck disable=SC2206  # the flattened line is a plain whitespace-separated argv
    base=($prod_line)
    for ((i = 0; i < ${#base[@]}; ++i)); do
        [[ "${base[i]}" == "--port" ]] && base[i + 1]=$BENCH_PORT
    done
    # The eval target authenticates from AB_API_KEY (the config's api_key_env). Reading the token
    # off the same launch line keeps the secret out of both this script and the config.
    AB_API_KEY=""
    for ((i = 0; i < ${#base[@]}; ++i)); do
        [[ "${base[i]}" == "--api-key" ]] && AB_API_KEY="${base[i + 1]}"
    done
    export AB_API_KEY
    log="$armdir/serve.log"
    # shellcheck disable=SC2086  # $extra is an intentional flag list, one arm per word
    setsid "${base[@]}" --request-log-jsonl "$armdir/requests.jsonl" $extra \
        >"$log" 2>&1 </dev/null &
    spid=$!
    ready=0
    for _ in $(seq 1 150); do
        curl -fsS --max-time 2 "http://127.0.0.1:$BENCH_PORT/health" >/dev/null 2>&1 && { ready=1; break; }
        kill -0 "$spid" 2>/dev/null || break
        sleep 1
    done
    if [[ $ready -eq 0 ]]; then
        echo "ARM ${name}-${suite} serve_failed see=$log" >&2
        tail -4 "$log" >&2
        kill -TERM -- "-$(ps -o pgid= "$spid" | tr -d ' ')" 2>/dev/null || true
        wait "$spid" 2>/dev/null || true
        failed=1
        continue
    fi
    grep -E "rounded|partials" "$log" | head -3

    cd "$REPO"
    rc=0
    PYTHONPATH="$REPO/eval" "$EVAL_PY" -m ninfer_eval run --config "$CONFIG" --suite "$suite" \
        >"$armdir/eval.log" 2>&1 || rc=$?
    echo "ARM ${name}-${suite} eval_rc=${rc}"
    run_dir=$(ls -1dt "$REPO"/profiles/eval/t10-decode-partials-ab/*/ 2>/dev/null | head -1)
    if [[ -f "${run_dir}/summary.json" ]]; then
        python3 - "$run_dir/summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for j in d.get("jobs", d.get("results", [])):
    print("    ", j.get("job_id") or j.get("id"), j.get("primary_metric"),
          j.get("score"), "n=", (j.get("counts") or {}).get("completed"))
PY
        cp "${run_dir}/summary.json" "${run_dir}/summary.md" "$armdir/" 2>/dev/null || true
    else
        echo "    no summary.json under $run_dir - see eval.log"
        tail -5 "$armdir/eval.log"
    fi
    kill -TERM -- "-$(ps -o pgid= "$spid" | tr -d ' ')" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
    sleep 5
  done
done

echo "DONE=$failed"
