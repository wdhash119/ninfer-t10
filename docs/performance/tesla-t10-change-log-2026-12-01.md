# Tesla T10 x4 / Qwen3.8-27B 变更与收益汇总（2026-11-27 → 2026-12-03）

存档性质：这一份是**台账**，不是分析。上限/达成率的推导在
`tesla-t10-ceiling-survey-2026-11-27.md`，逐项决策与推翻过程在
`tesla-t10-optimization-plan-2026-11-27.md`（变更 1–35），夜测原始数据在
`tesla-t10-p0-night-2026-11-27.md`。本文只回答两个问题：**改了什么**、**换来了多少**。

核对时间：2026-12-03 01:35（机器本地时间）。

---

## 0. 一页结论

1. **性能提升全部来自引擎侧的四个开关；模型权重一次都没有换过。** 这三天产出并实测了三个
   新工件，全部否决（两个负向、一个只有 +3%）。
2. **MTP3 聚合 decode 134 → ~368 tok/s（2.75×）**：并发 2 → 8 贡献 2.40×，int8 decode
   partials 贡献 +14.7%。
3. **并发 prefill 持续提升**：`NINFER_TP_PROMPT_PIECES=1` 先带来 +17~19%；12-03 将 Turing 的
   4 片改为 2 片后，C2/C4 8K 再快约 8%，C4 64K 再快 11%，代价是零（KV 池与峰值显存不变）。
4. **单流 decode 没有动**（131.8 tok/s 从头到尾）。所有"少搬字节"类杠杆在这台机器上失效，
   原因见 §5.3。
5. 已写进引擎但**故意没开**的：two-chunk 共享 prefill pass（被 MTP 挡住）、最后一块 chunk 的
   有界等待（0/6 触发）。

---

## 1. 已上生产的改动

### 1.1 参数与开关

| 日期 | 改动 | 实测增益 | 回退 |
|---|---|---|---|
| 11-27 → 11-28 | `--max-concurrency 2 → 4 → 8` | C2 聚合 134.0 → C4 246.4（**+84%**）→ C8 322（**2.40×**）；每流只降 9%（67.9 → 62.0） | 改回 `2`/`4` |
| 11-29 | `--tensor-parallel-decode-partials int8` | C8 聚合 320.5/322.2 → **368.9/367.9（+14.7%）**，7.7 → 6.9 ms/轮（两轮各） | 删掉这个开关（prompt 侧仍是 int8，成对规则要求两边都不宽于对方） |
| 12-01 | `NINFER_TP_PROMPT_PIECES=1` | 并发 2/4 下 **1,170/1,165 → 1,391/1,359 列/s**，KV 701,888 不变 | 去掉该 env |
| 12-03 | Turing prompt pieces **4 → 2**（仍由上述 env 启用） | C2/C4 8K **+8.0%/+8.45%**；C4 64K **+11.01%**，wall **-9.77%**；答案逐字相同，decode 不变 | 改回 4；其他架构始终保持 4 |
| 12-01 | 服务端换**干净树**编译 `2026-11-20.1-328-g272f86f7`（nvcc 13.4.92 / sm_75），`setsid` 分离启动 + 日志落盘 | 修掉"线上 binary 比 HEAD 旧"和"SSH 会话一断服务就没"两个运维隐患 | — |

代码位置：

- pieces：`src/models/qwen3_5/execution/text.cpp:3366-3371`（读 `NINFER_TP_PROMPT_PIECES`）、
  `text.cpp:2584-2606`（分片判定）、`text.cpp:2181`（`kTensorParallelPieceColumns = 384`）
- int8 decode partials：`apps/cli/options.cpp` + `include/ninfer/engine_options.h` +
  `src/models/qwen3_5/program/program_impl.cpp`（`c28b3f22`）；相位分格式的能力在
  `src/product/tensor_split_options.h`（`acb6061b`）
- 精度门禁（decode 数值类改动专用，ppl 看不见这个杠杆）：
  `eval/run_t10_decode_partials_ab.sh`、`eval/configs/t10-decode-partials-ab.yaml`

### 1.2 累计对照（同工件、同 8K fixture、MTP3）

| 指标 | 11-27 基线 | 2026-12-01 | 倍数 |
|---|---:|---:|---:|
| MTP3 聚合 decode | 134.0（C2） | **368**（C8） | **2.75×** |
| prefill 并发 2 / 并发 4 | 1,170 / 1,165 列/s | **1,391 / 1,359** | 1.19× / 1.17× |
| 单流 MTP3 decode | 131.8 | 131.8 | 1.00× |
| prefill 单流 8K / 64K / 128K | 1,221 / 1,081 / 931 列/s | 同（12-01 起服自测 8.4K 单 prompt 1,645 列/s，属 pieces 的单流副作用，无对照） | ~1.0× |
| KV 池 / 最大上下文 | 701,888 / 262,144 | 701,888 / 262,144 | 不变 |
| 每卡峰值显存 | 7,729 MiB | 7,729 MiB | 不变 |

> 参数层面已确认无油水：`--prefill-chunk 4096` 与 `--draft-tokens 3` 就是最优（chunk 扫
> 1,203/1,221/1,175；draft 扫 97.9/**131.8**/125.1），生产参数不用动。

---

## 2. 模型权重侧：三个新工件，全部未晋级

生产权重始终是 `qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer`（20.13 GB，2026-10-09）。

| 工件 | 改了什么 | 实测 | 判定 |
|---|---|---|---|
| `coder390-fp8-to-q4q5-proposal-v2.ninfer`（18.21 GB，11-27 12:39） | 全部大权重转 `row_split_k128_v1`（唯一能吃 118 TF/s cuBLAS INT8 路的布局），每卡权重 5.03 → 4.55 GB | prefill 8K **1,556（+27%）**、64K **1,352（+22%）**；但 MTP3 decode 131.8 → **80.4（−39%）**，C4 聚合比 C2 还低 31% | **否决**：收益来自布局不来自模型（两个不同模型的 row-split 都是 1555/1562），但 decode 代价压倒 |
| `coder390-fp8-to-q4q5-dflash2.ninfer`（20.44 GB，11-27 22:00） | 加 DFlash2 草稿分量 | DFlash2/7 **75.0 vs MTP3 42.5（+76%）**——但那是在 **nvfp4** 工件上；9 个草稿回落到 48.7 ⇒ 拐点 = 7。生产 GGUF 工件上那套小 M verify kernel **根本不被路由** | **未上**：要先给 GGUF decode 路补 kernel；等行宽时它自己多花 53% 轮时间 |
| `...-q4lynnstyle-q8mtp-q4ktier1.ninfer`（18.41 GB，11-28 10:50） | **只换打包不换模型**：102 个 `q6_K` → `q4_K`，−1.594 GiB（−8.50%），其余逐字节相同（`tools/convert/requant_blocks.py`，写 207 s） | rounds/s **+3.0%**、prefill **+3.5%**、TTFT **−3.4%**、每卡峰值 7,729 → 7,317 MiB（字节确实离了 DRAM）、ppl **+0.656%**（4 个域全变差） | **未晋级**：预测 +9.3% 实得 +3.0%。tier 2（−1.03 GiB）折算 +1.2%、tier 3 +1.0% ⇒ **量化线关闭**。它是唯一方向为正的权重改动，若目标转 prefill/TTFT 可直接复用 |

查明的权重事实（会反复用到）：

- 生产工件构成：`contiguous_le_v1` 679 / `gguf_blocks_v1` 263 / `row_split_k128_v1` 111 个对象；
  块权重里 `gguf_q6_k` 103、`gguf_q4_k` 66、`gguf_q5_k` 57、另有 `gguf_q8_0`。
- **row-split 只有 0.24 GB** ⇒ `--prefill-cublas` 在这个工件上基本是空开关（这也是 §3.1 关闭的
  根因之一）。
- 工件对象的 `offset` 是 **payload 相对**，payload 起点 = 文件大小 − `payload_bytes` = **339,968**
  （`eb59949b`）。按文件偏移读块会得到 absmean 1.07e6 且 2–3% 的 `d` 是 NaN。
- 工件 `provenance`：块权重来自外部 GGUF（Q4LynnStyle），基座与那份 GGUF **都不在本机**，
  本机只有 FP8 源（14 shard）。

### 2.1 权重侧新增工具（入库）

| 文件 | 作用 | commit |
|---|---|---|
| `tools/convert/quantization/ggml_blocks.py` | q4_K / q6_K / q8_0 块读写。块内 144 字节布局与 llama.cpp `quantize_row_q4_K_ref` **逐位一致**；对工件真实块往返相对 L1 **0.027** | `2d5ca3a2` `eb59949b` `f4789d49` |
| `tools/convert/requant_blocks.py` | 就地重量化（只改目标张量，其余逐字节复制） | `f4789d49` |
| `tools/artifact/bindings.py` | 用 manifest 的 `bindings`/`uses` 把 object id 精确配对到参数名（瞎配对会得出 1.416 这种假误差） | `f4789d49` |
| `tools/bench/flatten_launch_script.py`、`tools/bench/make_copy_fixture.py` | A/B 工装：摊平 launcher 的 `PARAMS=( )`；生成"整文件重打只改一行"的 copy 夹具 | `0ee8b67c` |

---

## 3. 已实现但**未开**、以及已关闭的方向

### 3.1 已关闭（都有实测，防止重复劳动）

| 方向 | 结论 | 证据位置 |
|---|---|---|
| **P1-1A** prefill 走 cuBLAS INT8 | 三次尝试、三次 kernel mix 显示 **0 次启动**或负向。最终定位是 `src/models/qwen3_5/execution/parameters.cpp:41-46` 只允许 row-split 的 q4/q5 升级 policy。**INT8-MMQ 是本工件在这台机器上的局部最优** | `0b3915d8` `3e4dc204` `c2a83af2` `e8141bf3`；kernel `src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu`、hook `src/ops/wrapper/linear_add.cpp:239` |
| ngram copy 提案（`--ngram-draft-tokens 15`） | copy 夹具 2.77×，但生产 agentic 流量：输出 tok/s **−6.7%**、TTFT p90 **+178%**、KV 容量 **−22%**。copy 只落在 2.3% 的轮里，且挤掉神经草稿位置（accept 54.8% → 50.4%）⇒ **测出来的"维持 0"** | `0ee8b67c`；夹具 `tools/bench/make_copy_fixture.py` |
| 非均匀 `--tensor-split` | row-split 工件 prefill **−89%** 只换 +3% decode；GGUF 工件 −3.2%。顺带纠正：它**不会**让 C1/C2 的 CUDA Graph 捕获失败（launcher 注释需要更新） | 夜测 §D/E |
| attention splits 到 128K/256K | 无翻转，强迫分裂的惩罚随长度**变大** | 计划 变更 26 |
| TP 交换（协议形态 / launch / 融合 / 字节） | 四个方向各有墙钟实测，全部到底；载荷 <320 KiB 再减半一分不省 ⇒ int4 未写即取消 | 计划 变更 20–22；`.memory/tp-exchange-protocol-floor.md` |
| 更大 cuBLAS tile 预算、dequant/GEMM overlap、QPN 第四轮、Marlin 现状续投、把 V100 的 `m8n8k4` 搬过来 | 前三项前人/本轮已写成负结果；`m8n8k4` 在 sm75 上只有 **11.3 TF/s = 12.7%** 且能静默编译 | 计划 §7、调研 §6.3 |

### 3.2 已实现、故意没开

| 项 | 状态 | 为什么没开 |
|---|---|---|
| two-chunk 共享 prefill pass（`NINFER_PREFILL_BATCH_STAGED`） | **折叠第一次真跑通，输出逐字相同**；并发 4 有一对折了，那批 12.97 s vs 未折孪生 14.21 s（≈+9%） | 它要 6.4% 的 KV 池（701,888 → 656,960）换，而 batched pass 对任何带初始投机状态的 lane 直接拒：引擎原话 `prefill batch unit refused: initial_mtp_extent`。生产跑 `--spec mtp --draft-tokens 3` ⇒ 那份 KV 白付。解锁条件 = 给 batched pass 一条**按 segment 续接 `initial_mtp_extent`** 的路（pieces 已经为 GDN state 做过同形状的事） |
| 最后一块 chunk 的有界等待 | 已实现（`3021c376`） | 生产 0/6 触发（hold 500 ms 也没等到） |
| q4 小 M 路由修复 | 已入库（`43d43976`，`src/ops/linear/q4/q4_general.cu`）：>8 行配置 **+40~43%** | 对生产 GGUF 工件**惰性**（decode 走 `mul_mat_q`，那路不被路由）。等行宽配置时用得上 |
| 启动自述 `prefill batch \| one-pass route off` | 永久诊断（`4d25ffe3`） | 不成立的那一项是 `stage_runtime`；现在一眼能看出共享 pass 为什么不走 |

设计文档：**`docs/maintainer/shared-prefill-pieces-design.md`**（`782913cc`）——pieces 今天的六道门
（含文件行号）、batch 过不去的确切原因、要改成"每个 (piece, 段) 一个 causal envelope"的式子
（`segment_slice` + `behind = seg.columns − slice_end`），以及 GDN 层在 piece 边界不能重放段状态这个
最贵的坑。**一个此前怀疑的门槛被工件自己否证**：64 层全是稠密 `mlp/gate|up|down`、无专家张量，
所以 pieces 的 `dense` 门在本模型成立。

相关实现：`text.cpp:2813-2863`（每片自己的列偏移）、`text.cpp:3462-3468` 与
`src/models/qwen3_5/program/planning/startup.cpp:434-439,519`（每条 lane 自己的 MTP 深度，
不再把共享 pass 关成一条 lane 的容量）、`src/models/qwen3_5/program/prefill.cpp`（逐条命名拒绝原因，
`bedb7914`）、TP 链路 `src/runtime/`（放宽成每 (rank, hop, 方向) 一个缓冲，`4c1d198c` 之后的修复）。

---

## 4. 真实流量侧查到的一个非平凡事实（尚未变成改动）

`request_done` 事件里 `result.computed_prefill_tokens` 与 `timings_seconds.prefill` 可以直接把
"复用深度"换成 GPU 秒，不用猜：

- prompt ≥20K 的 471 条：prompt 共 33.23M tok，其中真算 **4.31M（13.0%）**，prefill 墙钟 83.6 min。
- 一个 164,901 token 的 prompt：命中 10 个 anchor 时 prefill **2.1 s**，只命中 1–2 个时 **188 s**。
- 但**因果曾被猜错**（`67a0c784`）：那 12 条 190 s 的巨型 prompt 全是 `message_count=1,
  tool_count=0, has_tool_history=false` —— 是长上下文评测的单条巨型消息，不是留不住 anchor 的
  agent 会话。prefill 侧剩下的墙就是**长 prompt 吞吐本身**。

---

## 5. 度量学修正（不看这三条，本仓库的数字会把人骗到）

1. **只看 tok/s 会漏掉退化**：SM75 上 `cublasGemmEx(16BF,16BF,32F)` **不落 tensor core**
   （退化成 `magma_sgemmEx_kernel`，GPU 时间 **3.5×** 于它替换掉的 `mul_mat_q`），而三档 prefill 的
   wall 全是 **+0%**。判定必须看 kernel mix（`nsys` + `decode.mtp_round` NVTX 区间）。
   `.memory/sm75-cublas-bf16-no-tensor-cores.md`
2. **run-to-run 抖动 ~7%**：同配置两次 pieces 对照测得 1,484/1,443 与 1,385/1,354；控制组自己的
   ms/轮能摆 7.0 → 7.7（±8%），比被测量还大。⇒ 单轮 cadence A/B 无意义，**小于 ~10% 的单臂差不算
   结论**；只有 spec 计数器（tokens/round、accept）可复现。
3. **C8 那一轮只有约 1/3 是权重带宽**：−8.50% 权重字节只换 +3.0% rounds/s，而真的逐字节全读的
   prefill 也只 +3.5%。"129.4 rounds/s = 374/375 GB/s"是记账巧合。**所有"少搬字节"类杠杆按 1/3 折算**
   再决定投不投。`.memory/t10-decode-c8-bandwidth-saturation.md`
4. 剖面配方有四个静默失败陷阱（`nsys --delay` 会让 graph 与 NVTX domain 在采集前就完成；kernel 记录
   必须按 `deviceId` 分开；NVTX 名字在 `textId` 列）：`.memory/nsys-profiling-ninfer.md`

---

## 6. 现场状态

```
HEAD              5894379（合入 upstream 009f86c48 / 2026-12-05.6）；两片 prefill 在 e3a6947
线上              用户已停服务供 A/B；测试用 18080，结束后无 listener、四卡显存均为 0
服务端            build/apps/ninfer-serve  2026-12-02.2-63-gf5c095fc-dirty（nvcc 13.4.92 / sm_75；
                  测的是未提交的两片代码，即 e3a6947、现 HEAD 5894379 的祖先）
权重              qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer
启动脚本          /public/llm/ninfer-qwen3.8-27b-tuned.sh   [start|stop|status|restart]
已验证据          NINFER_TP_PROMPT_PIECES=1；Turing 默认两片；8K/64K NIAH 答案逐字一致；
                  C2 8K 最终无实验变量对照 1,700.9 tok/s；runtime_mechanisms_test 通过
回退              git revert e3a6947（或把 text.cpp 的 maximum_pieces 由 2 改回 kPieces）
历史档位          .bak-20261127-pre-c4（C2）→ .bak-20261128-pre-c8（C4）
                  → .bak-20261129-pre-int8partials（C8）→ tuned（pieces）→ 现两片
```

运维坑（已进 memory）：`/public/llm/ninfer-qwen3.8-27b.pid` 已过期（写着 1262042，实际 1294763）——
pid 文件不能当身份判据，要读 `/proc`；起服务一律 `setsid`，`nohup &` 会跟调用它的进程组一起被收掉
（实测两次把生产带走）。

---

## 7. 2026-12-03：Turing prefill 从四片改为两片

此前只测过“整 chunk”与“四片”，没有扫中间点数。本次用同一个 binary、同一个 artifact、MTP3、
4096 chunk、int8 KV/partials、无 prefix reuse，按 `2 → 4 → 2` 等顺序交错，避免把 build 或时间漂移
当成收益。

| 点位 | 两片（两轮） | 四片（两轮） | 结果 |
|---|---|---|---|
| C2 / 8K prefill | 1,717.3 / 1,705.0 tok/s | 1,588.4 / 1,581.2 tok/s | **约 +8.0%** |
| C4 / 8K prefill | 1,708.5 / 1,691.4 tok/s | 1,562.6 / 1,571.6 tok/s | **均值 +8.45%** |
| C4 / 64K prefill | 1,453.8 / 1,335.7 tok/s | 1,274.1 / 1,238.7 tok/s | **均值 +11.01%** |
| C4 / 64K 整批 wall | 185.55 s（均值） | 205.65 s（均值） | **-9.77%** |
| C4 / 64K 平均 TTFT | 114.11 s | 125.58 s | **-9.13%** |

C4/8K 的三片只有 1,547.6 / 1,540.1 tok/s，比四片还差，所以不保留通用 cardinality 旋钮，直接把
**Turing 且启用 pieces** 的片数上限改为 2；其他架构仍为 4，Turing 未启用 pieces 时仍走整 chunk。
所有 NIAH 请求逐字为 `ORCHID=493817; COLOR=COBALT`，峰值显存不变。最终不带实验变量的 C2/8K
对照为 1,700.9 tok/s。

最终二进制的 512-token decode 复核：C4/C8 聚合输出均值 **204.1 / 263.8 tok/s（C8 +29.3%）**，
每流 51.0 / 33.0 tok/s；按 lane 数归一化后的 batch round 为 10.89 / 7.30 ms，acceptance 约
0.60 / 0.61。与既有 C8 记录一致，本次 prefill 调度没有 decode 回归。原始结果在
`profiles/bench/t10-plan-20261127/matrix-piece-count*-20261203/` 与
`matrix-concurrency-final-20261203/`。

---

## 8. 未闭合项

| # | 事项 | 现状 |
|---|---|---|
| 1 | **真实流量复核 +14.7%** | 线上 ≥4 lane 的 decode 区间**只有 11-28 那 6 段**（中位 276.3、p90 346.1，即记录里的 276/329 基准）；11-29 晋升后至今没有满道区间。单流中位 45–67 → 11-30 已到 114.4（n=77），但负载混杂，**不算证据**。白天积累后读 `/public/llm/qwen3.8-27b-ninfer.jsonl` |
| 2 | **GPQA 没跑** | int8 decode partials 的精度证据 = AIME26 n=30（21/30 → 22/30）+ NIAH 三深度。accept 掉了 1.8 个点是"greedy 走另一支"的真机制 ⇒ **代码类任务若回归，先回滚这个开关再找别的原因** |
| 3 | **共享 prefill pass 的解锁条件** | 给 batched pass 一条按 segment 续接 `initial_mtp_extent` 的路（形状同 pieces 已经为 GDN state 做的 per-segment 续接）。设计在 `docs/maintainer/shared-prefill-pieces-design.md`；判据也写好了：能折两个完整 chunk（≈7,168 列）且文本逐字相同、pair 收益明显超过 1,792 列时测到的 +2.5% —— 否则这条线带数字收掉 |
| 4 | **8 lane 以上仍保持 MTP** | 当前超过 8 lane 后整轮退成普通 decode；不能把 C16 plain 与 C8 MTP 当同配置比较。要越过 C8，需要扩展 speculative-row 容量并重新测 acceptance 与 round cost |

已关闭的旧候选：`0.93 ms` exchange barrier 的独立探针显示 90% 是 flag latency，peer-read 实测反而慢
2~5%；launcher 的 CUDA Graph 注释也已更新，不再列为待办。

---

## 9. 原始数据与可复现性

- 所有基准脚本与结果在 `profiles/bench/t10-plan-20261127/`（**`profiles/` 在 `.gitignore` 里，只在
  磁盘上、不在版本库**）：`run_night.py`（A–H、R、S 块）、`round_cadence.py`、
  `p0_2_decode_profile.sh`、`ab_stats.py`、`arm_stats.py`、`validate_q4k.py`、各 `matrix-*` 目录与
  `ppl-u-*/report.json`。
- 验收报告固定表头：`artifact | KV dtype | spec+window | split | profile digest | chunk | partials | C`。
- 路由 key 实测差 <5% 不得当结论（同 build 两次标定已 11 个 key 不一致）；两轮交错 + 固定 NIAH + ppl
  + 每 rank 峰值显存。
