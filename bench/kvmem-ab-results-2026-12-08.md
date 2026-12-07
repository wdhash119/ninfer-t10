# KVMem on T10 — first A/B (2026-12-08)

Four Tesla T10 (SM75, 16 GB), 46 GB RAM, no swap, NVMe. Reproduce with
`bench/kvmem_ab.sh` (client: `bench/kvmem_ab.py`); raw per-turn data in
`/public/bench/kvmem-ab/*.json`.

## Workload

Two conversations grow in lockstep, 6 turns each, ~3k prompt tokens per turn, 160 tokens
generated per turn, temperature 0. By the last turn each request reads an ~17.9k-token prefix
that the other conversation has been pushing out of device KV.

Dense arm: `qwen3.8-27b-...-q8mtp` on devices 0,1 with heads tensor parallelism, MTP draft 4,
`--kv-dtype rk4v4`, `--max-context 24576 --kv-capacity 24576`, 2 lanes.
MoE arm: the serving artifact `qwen4-35b-a3b-...-q4_k_xl-q8-engram` on 4 devices, pipeline 20,20
plus heads TP, `--spec none`.

KVMem arms add `--no-prefix-reuse --kvmem-budget 8192 --kvmem-gen-reserve 4096
--kvmem-host-mib 6144 --kvmem-disk-path /public/llm/kvmem-scratch --kvmem-disk-mib 49152`,
which is also what pins capacity: KVMem requires `--kv-capacity == (budget + reserve) x lanes`.

## Time to first token, turns 2-6

| arm | mean TTFT | worst TTFT | note |
| --- | --- | --- | --- |
| dense-off (tree prefix cache on) | 3.55 s | 3.68 s | device KV hits carry the prefix |
| dense-nocache (`--no-prefix-reuse`) | 14.05 s | 21.63 s | the prefix is re-prefilled every turn |
| dense-legacy (KVMem legacy recall) | 17.48 s | 29.66 s | recall costs more than re-prefill here |
| dense-layerwise | — | — | engine crash, see below |
| moe-off | 1.85 s | 1.89 s | |
| moe-kvmem | — | — | refused: `KVMem is not supported for qwen4_exp` |

## What the numbers say

* The workload does evict: turning off the tree's own prefix cache costs 4x, so there is real
  history to recover and a real gap for a recall layer to close.
* KVMem's legacy route did not close it on this hardware. At these budgets it re-injects history
  slower than SM75 re-prefills it, and it caps the prefill chunk at the append reserve (`R`),
  which the dense arm paid for on every turn.
* The layerwise route — the one the port exists for — died at turn 1:
  `native Query projection leaves no admitted KV/state staging space`. Its staging plan needs
  room the current sizing does not leave at `B+R = 12288` tokens per lane on 16 GB cards.
* KVMem is architecture-gated: the capability JSON advertises `Qwen3_5ForCausalLM` only, and the
  MoE serving artifact (`qwen4_exp`) is refused at startup. A TP4 production route therefore needs
  either a dense Qwen3.5-fronted deployment or the gate widened — `max_devices: 2` was not the
  binding limit, the architecture was.

## Port-level fixes found by the sweep

* `src/ops/linear/linear.cpp`: KVMem's GGUF share unit of 128 rows interacts with this tree's
  tensor-share planner, which intersects the unit of every projection in a layer; on the MoE a
  Gated DeltaNet `b_projection` only carries a few rows per head, so all head-granular cuts
  disappeared and a 16-head tensor split into one share (`a dimension of 16 divides into 1 shares
  at most, fewer than the 2 ranks`). GGUF keeps the neutral unit here; the local GGUF kernels own
  their tile alignment.
* `src/serve/serve_options.cpp`, `src/runtime/engine/model_instance.cpp`: KVMem's admission compared
  `options.speculative.mtp_attention_window` (a `std::optional<std::uint32_t>` in this tree) to `0`,
  which is false when unset, so KVMem rejected every configuration. Now `value_or(0)`.
  `serve_options.cpp` also gained named conditions plus `NINFER_KVMEM_ADMISSION_DEBUG=1`, which is
  what located the clause.

## Follow-ups, in priority order

1. Make the layerwise route fit: smaller `B`/`R`, or fix the staging-space plan it rejects itself with.
2. Measure layerwise against `dense-nocache` once it starts — the comparison of record.
3. Decide the production question: dense Qwen3.5 deployment with KVMem, or widen KVMem to
   `qwen4_exp`.
4. Revisit the legacy route's prefill-chunk cap (`R`) before trusting its throughput numbers.
