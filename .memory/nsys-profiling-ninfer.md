---
name: nsys-profiling-ninfer
description: Working recipe for nsys kernel-level profiles of ninfer-serve — collect from process launch, slice by NVTX round ranges, split per device, and never inherit PORT from the environment
type: how-to
---

Four traps, all of which produced garbage profiles before being fixed
(working scripts: `profiles/bench/t10-plan-20261127/p0_2_decode_profile.sh` and
`analyze_decode_profile.py`):

1. **Never use `--delay`/`--duration`.** CUDA graphs are captured and the NVTX domain is registered
   during start-up; anything that happened before collection began comes out uninstrumented, so a
   delayed window reports only `probe_kernel` (88 instances) and `nvtx_sum` returns no data.
   Collect from process launch and stop with `kill -INT` — nsys then finalizes the report.
2. **NVTX range names live in the `textId` column** of `NVTX_EVENTS` (joined against `StringIds`),
   not `nameId`; and only eager rounds emit them — CUDA-graph replay emits none, so one request of
   400+ decode rounds yields ~6 `decode.mtp_round` spans. Slice on the union of those spans.
3. **Kernel records cover all four GPUs in one table** (`deviceId` column). Summing without
   splitting reports absurd utilisation (223% "GPU busy" for a 79%-busy round).
4. **Do not inherit `PORT`** — a supervising shell can export `PORT=30141`, and the server then dies
   with `cannot bind 127.0.0.1:30141` (`src/serve/operational_log.cpp:711`). Pin the port inside the
   script (`SERVE_PORT=18081`). The benchmark driver uses its own constant 18080 and refuses to run
   when something healthy is already listening there.

**Why**: each of these fails silently — the profile "succeeds" and returns a single kernel — so the
mistake is usually noticed only after the whole night's measurement window has been spent.

**How to apply**: when profiling decode, use `--trace=cuda,nvtx --cuda-graph-trace=node --sample=none
--cpuctxsw=none`, drive one long greedy decode, then analyse the sqlite directly. For interpreting the
result: weights per card ÷ per-round GPU-busy time gives the effective bandwidth, which is the number
the decode work is actually judged against (375 GB/s measured on this box).

**Related**: [[prefill-cublas-needs-row-split]], [[production-t10-instance-launch]]
