# Tesla T10 x4 / Qwen4-35B-A3B 并发与 KV 深度调优（2026-12-05）

## 方法与数据

真实 UD-Q4_K_XL 工件，2026-12-05.1 上游合并构建，4×T10、TP4、device experts、disk n-gram、
INT8 prompt/decode partials、Vision 常驻、prefill chunk 4096。使用 `tools/bench/serve_load.py`
的 streaming API；chat 每请求固定输出 256 tokens，`ignore_eos=true`。报告聚合与稳态 decode
吞吐，稳态窗口忽略最后一个 token 和调度空闲。原始 JSON、请求行、启动日志和固定问题响应位于：

`/public/llm/models/qwen/ninfer-qwen4-35b-a3b-q4/tuning-2026-12-05/`

## 短聊天：KV 与 MTP 宽度

| 配置 | 客户端 | 聚合 tok/s | 稳态 tok/s | TTFT p50 | ITL p50 / p99 | GPU0 峰值 |
|---|---:|---:|---:|---:|---:|---:|
| INT8，MTP7，262K/单路 | 1 | 95.1 | 103.0 | 225 ms | 16.2 / 20.7 ms | 13,875 MiB |
| INT8，无 MTP，64K/4 路 | 4 | 143.0 | 159.2 | 544 ms | 24.9 / 44.6 ms | 12,377 MiB |
| INT8，MTP3，64K/2 路 | 2 | 123.3 | 135.1 | 189 ms | 30.6 / 31.5 ms | 12,511 MiB |
| INT8，MTP1，64K/4 路 | 4 | 179.6 | 211.7 | 581 ms | 33.2 / 52.1 ms | 13,593 MiB |
| rk4v4，无 MTP，64K/4 路 | 4 | 149.8 | 167.5 | 544 ms | 23.5 / 43.0 ms | 11,757 MiB |
| **rk4v4，MTP1，64K/4 路** | **4** | **184.8** | **223.7** | **578 ms** | **31.9 / 57.7 ms** | **12,843 MiB** |
| INT8，MTP3，64K/4 路 | 4 | 81.5 | 85.0 | 606 ms | 113.0 / 166.5 ms | 13,627 MiB |
| INT8，无 MTP，32K/8 路 | 8 | 204.2 | 240.2 | 1,517 ms | 32.2 / 158.0 ms | 12,649 MiB |
| **rk4v4，无 MTP，32K/8 路** | **8** | **213.3** | **253.5** | **1,461 ms** | **31.0 / 150.3 ms** | **12,029 MiB** |

MTP1 在 4 路时满足 4×(1+1)=8，仍走 few-launch MoE。MTP3 在 4 路时为 T=16，吞吐近乎
减半，验证了 verification 宽度而非单纯接受率决定并发收益。MTP1 的固定自然停止问题在单流
也达到 111.6 tok/s，高于 MTP7 的 105.4；本工作负载不宜盲目增加 drafts。

rk4v4 相对 INT8 在同一路径稳定快约 5%，并降低显存：4 路无 MTP 的 GPU0 峰值减少约
620 MiB；8 路的每卡最低空闲从 3.22 增至 3.83 GiB。

## 长上下文与设备 checkpoint

`--devices` 在 Qwen4 上使用原 checkpoint catalog；Qwen4Exp 不支持 hybrid prefix cache。
设备侧除了活跃 lane 的 GDN state，还默认保留 `min(concurrency,8)` 份 checkpoint。降低
`--device-state-slots` 可以减少这部分，但不能消除长 KV 本身的压力。

| 配置 | 客户端 | 聚合 tok/s | 稳态 tok/s | 结果 |
|---|---:|---:|---:|---|
| rk4v4，MTP3，262K/2 路，state=0 | 2 | 133.5 | 148.0 | 通过，峰值约 14.3 GB |
| rk4v4，MTP1，131K/4 路，state=1 | 4 | 185.2 | 220.1 | 通过，峰值约 14.0 GB |
| rk4v4，MTP1，262K/4 路，state=0 | 4 | — | — | 启动 OOM |
| INT8，MTP7，262K/4 路 | 4 | — | — | 启动 OOM |

因此当前可用的长上下文边界是 **262K/2 路**；均衡配置选择 **131K/4 路**。

## 8K 文档并发

使用 40 KB WikiText 输入，prompt 目标 8,192 tokens，输出仍为 256 tokens。

| 配置 | 客户端 | 稳态 tok/s | TTFT p50 | ITL p99 |
|---|---:|---:|---:|---:|
| INT8，MTP7，单路 | 1 | 116.4 | 4.10 s | 21.6 ms |
| rk4v4，MTP1，4 路 | 1 | 123.1 | 4.07 s | 15.9 ms |
| **rk4v4，MTP1，4 路** | **4** | **221.5** | **15.17 s** | **2.10 s** |
| rk4v4，无 MTP，8 路 | 4 | 150.4 | 14.24 s | 1.81 s |
| rk4v4，无 MTP，8 路 | 8 | 239.0 | 33.38 s | 1.85 s |

8 路在 8 个长文档时只比 4 路 MTP1 多约 8% 稳态吞吐，但 TTFT 超过两倍。混合 prefill/decode
负载选择 4 路 MTP1；纯批量、可接受排队的吞吐任务才选择 8 路无 MTP。

## rk4v4 质量检查

真实 Q4 权重，WikiText 00 的前 40 KB，9,234 个评分 tokens，context 4096、stride 2048：

| KV | PPL | 相对变化 | 评分 tok/s |
|---|---:|---:|---:|
| INT8 | 6.52286 | 基准 | 689.8 |
| rk4v4 | 6.57269 | +0.76% | 732.7 |

固定问题在两种 KV 下均连贯并正常停止，但不要求跨 KV/草稿配置逐 token 相同。上述 PPL 只是
一个短英文语料检查，不能替代具体业务的中文长上下文质量评估。

## 历史缓存的负结果

`history` 测试的 warm/actual 请求共享文档与前一个 assistant turn，但默认、
`--auto-long-anchors`、以及 anchors+`--derive-session-keys` 三次均为 0 cached tokens。
因此本轮不把 prefix 命中计入收益，也不把这些选项加入默认脚本。需要另做带明确
`X-NInfer-Session-ID` 的真实多轮对话测试，才能判断 catalog 的会话复用。

## 启动 profile

`/public/llm/ninfer-qwen4-35b-a3b.sh` 提供四个实测组合：

- `balanced`（默认）：131K、4 路、MTP1、rk4v4、state=1、decode-rounds-per-prefill=8。
- `long`：262K、2 路、MTP3 adaptive、rk4v4、state=0。
- `throughput`：32K、8 路、无 MTP、rk4v4。
- `single`：262K、单路、INT8、MTP7 adaptive 的原始基线。

本轮未测 2TP+2PP：当前 `--tensor-parallel` 在所有 `--devices` 上分摊每一层，并拒绝
`--stage-layers`。实现真正的 PP×TP device mesh 是核心执行器工作，不是启动参数组合。
