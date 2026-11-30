---
name: kvmem-layerwise-cannot-run-on-the-tp4-production-route
description: The merged ninfer-t10+KVMem binary self-reports layerwise recall as max_devices 2 and opts lanes out of shared prefill, so on this 4xT10 box KVMem cannot ride the tuned TP4 + concurrent-prefill production route — it needs 2xTP2 instances or a validated 4-rank path
type: fact
---

`build/apps/ninfer-serve --kvmem-capabilities` on the merged tree (built 2026-11-30) declares:

```json
"layerwise": { "available": true, "kv_formats": ["bf16","int8", ...], "max_concurrency": 8,
               "max_devices": 2, "parallel_modes": ["single","pipeline","tensor"],
               "minimum_window_tokens": 256,
               "model_architectures": ["Qwen3_5ForCausalLM"],
               "speculative": { "mtp": { "available": true, "adaptive": true, "max_draft_tokens": 15 } } }
```

So int8 KV, 8-way concurrency and adaptive MTP are all admitted — but **`max_devices: 2`**, while this
deployment runs `--devices 0,1,2,3 --tensor-parallel`. The cap is an advertised literal at
`apps/serve/main.cpp:238` (the KVMem launcher gate), not an engine check; the engine does build a
per-rank `kvmem::PageSoftmaxCuda` scorer for ranks > 0, so 4 ranks is a tuning question, not a wall.

Two runtime consequences that do hit production throughput:

- `prefill.cpp:2392` — with `kvmem_window_tokens` set, `prefill_batch_unit` refuses the lane
  (`refuse("kvmem_window")`): **shared/concurrent prefill passes are off** whenever KVMem window mode is
  on. Production leans on `--concurrent-prefill` (see [[prefill-is-exclusive-not-saturated]]).
- KVMem's own docs: the GPU-resident "resident-layer pressure" compaction is **single-GPU only** —
  "独立 MTP KV、多 rank … 沿用原恢复路径". Multi-rank falls back to the Host path, measured there at
  ~75 ms average window-refresh occupancy vs ~39 ms with the optimization (RTX PRO 6000, PCIe Gen5;
  this box measured **12.4 GB/s H2D / 13.2 GB/s D2H**, pinned, sm_75).

KVMem's published concurrency result (RTX PRO 6000, ~64k input, 8k output, C4/C8): decode −0.7% /
−2.8%, question-batch throughput +3.0% / +1.2%. That evidence is Blackwell-only — their SM75 note says
validation ran as *PTX on SM120*, never on a real Turing card, and wide-KV (a large part of their
prefill gain) is disabled on sm_75 because the kernel needs 96 KiB shmem vs the 64 KiB SM75 limit.

**Measured on this box 2026-11-30** (first real-Turing run of KVMem layerwise anywhere; merged tree,
TP2 = cards 0,1, `--max-context 131072`, C4, MTP3, int8 KV, B=32768 R=4096 H=12 GiB; control = the same
binary with `--no-kvmem` and `--kv-capacity auto`):

| point | control (no KVMem) | treatment (layerwise) |
|---|---:|---:|
| device KV capacity | 152,640 tokens (auto) | **147,456 tokens (explicit)** |
| per-card state | 3.27 / 3.21 GiB | 3.08 / 3.00 GiB |
| decode C1 | 45.9 tok/s | 47.1 tok/s |
| decode C4 aggregate | 67.8 tok/s (streams 17.0–34.5, uneven) | **100.6 tok/s** (streams 24.7–28.8) |
| 4 × ~38.6K prompt batch | 769.4 prefill tok/s, wall 200.7 s | 574.8 prefill tok/s, wall 268.4 s |
| needle at 30–39% depth | 0/4 (empty `content` — thinking on, harness artifact) | **4/4 exact** |

The +48% at C4 is **not attributable to KVMem alone**: the control could only fit by taking the
catalog-only options (`--device-state-slots 1 --kv-headroom-mib 512`, 5 device state slots) that KVMem
forbids, so the arms differ in context-cache regime as well. What is attributable: layerwise recall
returns the exact needle from paged history on sm_75 (4/4, `completion_tokens 5`, `reasoning_tokens 0`),
device KV footprint is essentially unchanged, and **prefill costs ~25% at C4**.

The option contract that decides whether an existing launch line can turn KVMem on at all
(`serve_options.cpp:2356-2415`) — production fails four of these today:

- rejects `options.interleaved` → **`--decode-rounds-per-prefill` and `--prefill-stall-budget-ms` must go**
- rejects `options.concurrent_prefill` → **`--concurrent-prefill` must go** (matches the
  `refuse("kvmem_window")` in `prefill.cpp:2392`)
- rejects `mtp_attention_window != 0` → **`--mtp-attention-window 4096` must go** (default is 0)
- rejects any checkpoint-catalog cache option *and* non-Legacy cache mode → **`--host-kv-mib`,
  `--device-state-slots`, `--use-original-prefix-caching` must go** (`--kv-headroom-mib` then also
  breaks, since it requires `--kv-capacity auto`)
- requires `--kv-capacity` to be **exactly `(B+R) × max-concurrency`** (`--kv-capacity auto` counts as
  explicit, so the production `auto` is rejected)
- requires `prefill_chunk <= R`, i.e. `--prefill-chunk 4096` needs `--kvmem-gen-reserve 4096`

**Why**: the integration question is "can KVMem keep C8 speed while giving full KV", and the answer is
bounded by two things nobody documented together — the 2-device advertise cap and the multi-rank
fallback to the slow restore path. Without them the plan reads as a drop-in.

**How to apply**: for a first A/B, run KVMem as **two TP2 instances** (or one TP2) rather than trying
to boot layerwise on TP4; compare against the C8 production point (321 tok/s aggregate,
[[production-t10-instance-launch]]). Only after a 4-rank run is measured should `max_devices` be raised.
Note TP2 itself only fits at `--max-context 131072`: at 262144 the plain control fails with
`minimum Engine runtime reservation requires 6.96 GB … only 5.52 GB available after weights on device 0`,
so a 2-card KVMem deployment must lower the context window too — KVMem's small device window does not
remove the reservation, because the reservation scales with `--max-context`, not with the KV window.
Host RAM is the other hard budget: 46 GiB total / ~29 GiB free / **no swap**, and one full 256K native
history costs ~12.3 GiB, so `--kvmem-host-mib` realistically tops out near 16 GiB (one 256K, or ~5×64K).
With KVMem on, the catalog is off (`context cache | root only`, `host_kv_bytes: 0`), so the 8 GiB
`--host-kv-mib` pin that production carries is freed for KVMem's own history.
Related: [kvmem-on-t10-needs-a-301-line-adaptation-patch](kvmem-on-t10-needs-a-301-line-adaptation-patch.md),
[[t10-decode-c8-bandwidth-saturation]].
