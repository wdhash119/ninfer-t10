---
name: tp-exchange-protocol-floor
description: A standalone probe measures the 4xT10 tensor-parallel exchange protocol at 18.0 us per exchange (90% flag latency, payload nearly free), so sync-protocol rewrites are worth at most 0.89 ms per card per decode round
type: fact
---

`profiles/probe-20261127/t10_tp_barrier_probe.cu` (build:
`nvcc -O3 -arch=sm_75 -o t10_tp_barrier_probe t10_tp_barrier_probe.cu`; ~60 MB per device, runs fine
next to an idle production server — it does **not** need the 8123 instance stopped) replays 130 chained
exchanges per rank inside a CUDA graph at the real geometry (row = 5120 floats, grid 2x256, the
engine's own flag protocol) and times four ranks replaying together. Results, stable to +-3% over
three passes (`t10_tp_barrier_probe.log`):

| mode | per exchange |
|---|---:|
| two barriers, 4 bytes (protocol floor) | 16.3 us |
| **current: two barriers, 15 KiB slice push + 15 KiB output push** | **18.0 us** |
| one barrier, 15 KiB slice push (not a correct whole row) | 11.3 us |
| one barrier, whole-partial 60 KiB push | 19.5 us |

So: one barrier round trip costs **6.85 us**; moving 30 KiB costs only **1.9 us** (the exchange is ~90%
protocol latency); and replacing the second barrier with a whole-partial push is a **net loss** (the
extra 45 KiB costs 8.2 us, ~5.5 GB/s effective, more than the barrier saves). Production pays ~30 us per
exchange (nsys p50) — the difference is arrival jitter, not imbalance: per-device non-sync GPU busy
differs by <1%, while rank 0 spends 43% more time inside the flag kernel than rank 3 (it launches first,
so it arrives first and waits longest).

**Why**: it kills two plausible optimizations before they cost a night — "merge a layer's two exchanges
into one flag round trip" and "reduce the payload" — and it caps what any sync-protocol change can win
at 6.85 us x 130 = **0.89 ms per card per round (~3%)**. The only way to also recover the jitter is
operator fusion (push in the producer GEMM epilogue, await at the top of the consumer kernel).

**How to apply**: before changing `src/core/tensor_parallel.cu`, price the change with this probe — it
answers in 90 s without touching the serving instance. Note two gotchas the first draft hit: CUDA graph
capture cannot use the legacy stream (create a nonblocking one), and passing a host-side pointer array
to the kernel makes every dereference a PCIe read (pass an args struct by value, as the engine does).
A single-barrier protocol also needs **3 slots**, not 2: with one barrier a peer can overwrite the slot
two exchanges later.

**修正 2 (2026-11-29, 3b 定价)**: 探针那些数（18-30 us/交换）是**背靠背串行**交换的地板，不是轮里每
个交换点的代价。在晋升后的配置上重测（`nsys/decode-prod-int8part`，用 `exchange_share_within_rounds.py`
只统计落在引擎自己 round 区间内的 kernel）：每卡片每轮 131 个交换点 x 3 次 launch = 394 次，交换
family 占 decode busy 的 9.8%，按真实 6.9 ms 轮折算 = 0.68 ms/轮 = **每次交换 1.7 us** —— launch 量级。
其中搬字节的 `copies_kernel` 单项 6.4%（0.44 ms），协议那截（flags + reduce 的 launch）约 0.1 ms。

所以拿探针数乘交换点数会高估一个量级（30 us x 131 = 3.9 ms，而轮里只有 0.68 ms）；而"把 barrier
 fused 掉"的天花板是协议那一截，约 **+1.5-2%**，不是 +15%。加上 block O 已经用墙钟证明换传输形态
（两程 -> 单程）轮长不动，**3b（producer epilogue push + consumer prologue await）关闭**；这条线上
只剩字节：int4 partials（约 +5%）或序列并行交换（约 +6-8%，手术更大）。

**Related**: [[nsys-profiling-ninfer]], [[production-t10-instance-launch]],
[the night measurements section 5](../docs/performance/tesla-t10-p0-night-2026-11-27.md)

**修正 (2026-11-28 03:15, block O)**: the fusion idea behind this note is **worth ~0**, measured.
`--tensor-parallel-transport peer-read` swaps the two-phase `peer_flags` exchange for the
single-round-trip `whole` form (the engine calibrates one route table per transport and prints it at
startup), and the round cadence is **identical** — C4 10.1 ms/round either way, C8 7.7 ms/round either
way; aggregate came out 2-5% *worse* for peer-read over four runs. So the 21.8%-of-round-GPU-time
figure for `tensor_parallel_peer_flags_kernel` is **spin-wait counted as busy**, not critical path.
Rule to keep: never price a waiting kernel from nsys percentages — use `round_cadence.py`'s ms/round
(or a wall-clock A/B). Related: [[decode-round-cost-artifact-gap]]
