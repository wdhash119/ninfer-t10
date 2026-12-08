#!/bin/bash
set -euo pipefail

ARM_NAME="${1:?usage: run_qwen4_arm.sh <arm_name> <binary_path> [extra_flags...]}"
BIN_PATH="${2:?usage: run_qwen4_arm.sh <arm_name> <binary_path> [extra_flags...]}"
shift 2

export CUDA_HOME=/usr/local/cuda
export CUDA_PATH=$CUDA_HOME
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NINFER_GGUF_MARLIN=0

MODEL_PATH="${MODEL_PATH:-/public/llm/models/qwen/ninfer-qwen4-35b-a3b/qwen4-35b-a3b-uncensored-ud-q4_k_xl-q8-engram.ninfer}"
PORT="${PORT:-8124}"
API_KEY="${API_KEY:-devTokenQWE123zxc123}"
MAX_CONTEXT="${MAX_CONTEXT:-524288}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
KV_DTYPE="${KV_DTYPE:-rk4v4}"
STAGE_LAYERS="${STAGE_LAYERS:-20,20}"
KV_RESIDENT="${KV_RESIDENT:-}"
EXTRA_BENCH_ARGS="${EXTRA_BENCH_ARGS:-}"

OUT_DIR="/public/src/ninfer-t10/profiles/bench/qwen4-t10-opt-20261208"
mkdir -p "$OUT_DIR"
SERVE_LOG="$OUT_DIR/${ARM_NAME}.serve.log"
VRAM_CSV="$OUT_DIR/${ARM_NAME}.vram.csv"
OUT_JSON="$OUT_DIR/${ARM_NAME}.json"

find_ninfer_pids() {
    ps -eo pid=,comm=,args= | awk '$2 ~ /^ninfer-serve/ {print $1}' || true
}
stop_ninfer() {
    local pids
    pids=$(find_ninfer_pids)
    if [ -n "$pids" ]; then
        echo "Stopping existing ninfer-serve PIDs: $pids"
        kill -TERM $pids 2>/dev/null || true
        for _ in $(seq 1 40); do
            if [ -z "$(find_ninfer_pids)" ]; then
                break
            fi
            sleep 0.5
        done
        pids=$(find_ninfer_pids)
        if [ -n "$pids" ]; then
            kill -KILL $pids 2>/dev/null || true
            sleep 1
        fi
    fi
    for _ in $(seq 1 40); do
        if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)" ]; then
            break
        fi
        sleep 0.5
    done
}

SERVER_PID=""
SAMPLER_PID=""
cleanup() {
    if [ -n "$SAMPLER_PID" ]; then
        kill "$SAMPLER_PID" 2>/dev/null || true
        wait "$SAMPLER_PID" 2>/dev/null || true
    fi
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 40); do
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                break
            fi
            sleep 0.5
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

stop_ninfer

CMD=(
    "$BIN_PATH"
    "$MODEL_PATH"
    --model-id Qwen4-35B-A3B
    --host 0.0.0.0
    --port "$PORT"
    --api-key "$API_KEY"
    --vision
    --vision-residency overlay
    --devices 0,1,2,3
    --tensor-parallel
    --expert-residency device
    --ngram-residency disk
    --tensor-split 1,1,1,1
    --tensor-parallel-prompt-partials int8
    --tensor-parallel-decode-partials int8
    --prefill-cublas
    --prefill-chunk "$PREFILL_CHUNK"
    --max-context "$MAX_CONTEXT"
    --kv-capacity auto
    --kv-headroom-mib 4096
    --kv-dtype "$KV_DTYPE"
    --max-concurrency "$MAX_CONCURRENCY"
    --device-state-slots 1
    --concurrent-prefill
    --decode-rounds-per-prefill 8
    --spec none
    --stage-layers "$STAGE_LAYERS"
)

if [ -n "$KV_RESIDENT" ]; then
    CMD+=(--kv-resident "$KV_RESIDENT")
fi
if [ "$#" -gt 0 ]; then
    CMD+=("$@")
fi

echo "=== Starting arm=$ARM_NAME port=$PORT max_context=$MAX_CONTEXT chunk=$PREFILL_CHUNK ==="
rm -f "$SERVE_LOG" "$VRAM_CSV"
"${CMD[@]}" >"$SERVE_LOG" 2>&1 &
SERVER_PID=$!

(
    while kill -0 "$SERVER_PID" 2>/dev/null; do
        nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits >>"$VRAM_CSV" 2>/dev/null || true
        sleep 1
    done
) &
SAMPLER_PID=$!

python3 /public/src/ninfer-t10/bench/qwen4_t10_bench.py \
    --port "$PORT" \
    --key "$API_KEY" \
    --arm "$ARM_NAME" \
    --out "$OUT_JSON" \
    --serve-log "$SERVE_LOG" \
    --vram-csv "$VRAM_CSV" \
    --server-pid "$SERVER_PID" \
    $EXTRA_BENCH_ARGS
