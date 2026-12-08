#!/bin/bash
# A/B harness for the KVMem port: the same workload with and without retained KV history.
# Each phase starts a server, waits for /health, drives two long conversations against a KV
# capacity small enough to evict them, then records the recall-side evidence from the log.
#
# KVMem pins the device KV to (budget + reserve) x lanes, so both arms run at the same capacity:
# 8192 tokens of selected history plus a 4096-token append reserve, times two lanes = 24576 tokens
# of device KV, against conversations that each grow past 16k.
set -u
ROOT=/public/src/ninfer-t10
OUT=/public/bench/kvmem-ab
DENSE=/public/llm/models/qwen/ninfer-qwen3.8-27b/qwen3.8-27b-pristinelyuncensored-lynnstyle-q8mtp.ninfer
MOE=/public/llm/models/qwen/ninfer-qwen4-35b-a3b/qwen4-35b-a3b-uncensored-ud-q4_k_xl-q8-engram.ninfer
SERVE=$ROOT/build/apps/ninfer-serve
KEY=devTokenQWE123zxc123
TURNS=${TURNS:-6}
CHUNK=${CHUNK:-16000}
GEN=${GEN:-160}
mkdir -p "$OUT"

wait_health() { # port timeout
    local deadline=$(( $(date +%s) + $2 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if curl -s -m 5 "http://127.0.0.1:$1/health" | grep -q '"status":"ok"'; then return 0; fi
        if ! kill -0 "$SPID" 2>/dev/null; then return 2; fi
        sleep 3
    done
    return 1
}

stop_server() {
    # ninfer-serve closes only on a second Ctrl+C within five seconds.
    kill -INT -"$SPID" 2>/dev/null; sleep 1; kill -INT -"$SPID" 2>/dev/null
    for _ in $(seq 1 40); do kill -0 "$SPID" 2>/dev/null || break; sleep 3; done
    kill -KILL -"$SPID" 2>/dev/null
    sleep 5
}

run_phase() { # name port model...
    local name=$1 port=$2
    shift 2
    local log=$OUT/$name.serve.log
    echo "PHASE_START $name $(date -Is)"
    CUDA_DEVICE_ORDER=PCI_BUS_ID NINFER_GGUF_MARLIN=0 setsid "$SERVE" "$@" --port "$port" \
        --api-key "$KEY" > "$log" 2>&1 &
    SPID=$!
    if ! wait_health "$port" 1800; then
        echo "PHASE_FAIL $name (server not serving)"
        grep -E "ninfer-serve:|ERROR|FATAL" "$log" | tail -4
        stop_server
        echo "PHASE_END $name"
        return 1
    fi
    python3 "$ROOT/bench/kvmem_ab.py" --port "$port" --label "$name" --turns "$TURNS" \
        --convs 2 --chunk-chars "$CHUNK" --max-tokens "$GEN" --out "$OUT/$name.json"
    echo "PHASE_BENCH $name rc=$? $(date -Is)"
    grep -iE "kvmem|recall|pressure|staged|history|startup stats" "$log" | tail -40 > "$OUT/$name.kvmem.txt"
    curl -s -m 10 "http://127.0.0.1:$port/metrics" > "$OUT/$name.metrics.txt" 2>/dev/null
    stop_server
    echo "PHASE_END $name $(date -Is)"
}

KVBASE=(--max-context 24576 --kv-capacity 24576 --max-concurrency 2 --prefill-chunk 4096
        --kv-dtype rk4v4 --tensor-attention heads)
SPEC=(--spec mtp --draft-tokens 4)
KVMEM=(--kvmem-budget 8192 --kvmem-gen-reserve 4096 --kvmem-host-mib 6144
       --kvmem-disk-path /public/llm/kvmem-scratch --kvmem-disk-mib 49152)
TP2=(--devices 0,1 --tensor-parallel --tensor-parallel-prompt-partials int8
     --tensor-parallel-decode-partials int8)

run_phase dense-off 18201 "$DENSE" --model-id Qwen3.8-27B "${TP2[@]}" "${SPEC[@]}" "${KVBASE[@]}"
run_phase dense-nocache 18204 "$DENSE" --model-id Qwen3.8-27B "${TP2[@]}" "${SPEC[@]}" "${KVBASE[@]}" \
    --no-prefix-reuse
run_phase dense-legacy 18202 "$DENSE" --model-id Qwen3.8-27B "${TP2[@]}" "${SPEC[@]}" "${KVBASE[@]}" \
    --no-prefix-reuse --kvmem "${KVMEM[@]}"
run_phase dense-layerwise 18203 "$DENSE" --model-id Qwen3.8-27B "${TP2[@]}" "${SPEC[@]}" "${KVBASE[@]}" \
    --no-prefix-reuse --kvmem --kvmem-recall-strategy layerwise "${KVMEM[@]}"

MOEP=(--devices 0,1,2,3 --tensor-parallel --tensor-split 1,1,1,1 --vision --vision-residency resident
      --expert-residency device --ngram-residency disk --tensor-parallel-prompt-partials int8
      --tensor-parallel-decode-partials int8 --prefill-cublas --prefill-chunk 4096 --stage-layers 20,20
      --max-context 24576 --kv-capacity 24576 --kv-dtype rk4v4 --max-concurrency 2
      --decode-rounds-per-prefill 8 --tensor-attention heads)
run_phase moe-off 18301 "$MOE" --model-id Qwen4-35B-A3B "${MOEP[@]}" --spec none
# KVMem refuses --concurrent-prefill and the snapshot-slot cache options: it owns history caching.
run_phase moe-kvmem 18302 "$MOE" --model-id Qwen4-35B-A3B "${MOEP[@]}" --spec none --no-prefix-reuse \
    --kvmem \
    --kvmem-recall-strategy layerwise "${KVMEM[@]}"

echo "ALL_PHASES_DONE $(date -Is)"
