# Qwen3.8-27B @ 4×Tesla T10：优化方案（2026-11-27）

配套调研：[`tesla-t10-ceiling-survey-2026-11-27.md`](tesla-t10-ceiling-survey-2026-11-27.md)
（本文所有"上限/达成率/实测"都指向那篇的 §1–§2，不重复推导）。
**P0 已于 11-27 18:20–19:55 跑完（35 点×两轮），结果与因此产生的改动写在
[`tesla-t10-p0-night-2026-11-27.md`](tesla-t10-p0-night-2026-11-27.md)；被推翻的结论已在本文就地改掉。**
本方案只回答三件事：**目标定在哪、按什么顺序做、每项怎么判定通过/回滚**。

代码位置都是 `/public/src/ninfer-t10` 下的相对路径。

---

## 1. 一条改变优先级的新事实

调研写完后又查了一遍准入函数，结论比报告的 A2 更硬：

```
src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu:432
    w4_cublas_prefill_supported() = is_row_split(weight.layout)
                                 && weight.group == 64
                                 && (Q4_G64_FP16 || (Q5_G64_FP16 && qhigh))
同一约束还出现在：
  src/ops/linear_swiglu/q4a8/a8_linear_add.cu:85
  src/ops/attn_input_proj/q4_q5/q4_q5_attn_input_a8.cu:76,79
  src/ops/wrapper/gdn_input_proj.cpp:277
```

本机现存工件的布局【实测1127，直接读 artifact 头】：

| 工件 | 大小 | 大权重布局 | 能否进 A8/cuBLAS-INT8 路 |
|---|---:|---|---|
| `q4lynnstyle-q8mtp`（**生产在用**） | 20.11 GB | `gguf_blocks_v1`（q4_k/q5_k/q6_k/q8_0，263 个）；row-split 只有 0.24 GB | **否** |
| `q4_k_m-v3` | 17.84 GB | **全部 `row_split_k128_v1`**（q4_g64_fp16 7.04 + q5_g64_fp16 7.54 + q8_g32 3.20） | **是** |
| `nvfp4-quasar-proposal` | 21.59 GB | `block_scale_k16_m128x4_v1`（nvfp4 13.68 GB） | 否（走 nvfp4 自己的路） |
| `nvfp4-w4a4-mtp-dflash2` | 23.76 GB | `row_scale_v1`/`block_scale`（fp8_row 11.9 + nvfp4 8.42） | 否 |

也就是说：**生产启动行里的 `--prefill-cublas` 在 q4lynn 上基本没有生效**，
1,208 tok/s 全部来自 vendored llama.cpp 的 `mul_mat_q`（Nsight 里 64%，见调研 §3.2），
而那条 118 TF/s 的 INT8-TC 路（`cutlass_75_tensorop_i8816gemm_s8_*`）只覆盖了 0.24 GB 权重。
同时 `q4_k_m-v3` 只有 17.84 GB → 每卡 4.46 GB → **decode 线 84.1 tok/s**（q4lynn 均衡 74.6）。

→ **P0-1 就是把这个已在盘上的 row-split 工件在当前 build + 当前 125-key profile 上重测**，
它一次回答两个问题（INT8-TC 覆盖率是否真的抬 prefill；少 2.3 GB 权重是否抬 decode）。

---

## 2. 目标

**已定的主 KPI：并发聚合吞吐**（多会话吞吐优先）。因此本文的验收主表是
**C1/C2/C4/C8 聚合矩阵**（prefill / plain / MTP 三口径分列），单流峰值降为次要；
P1 里 **并发边际成本（原 P1-4）提到首位**，P2 里 mixed-batch（原 P2-5）提到首位。

口径四个永不互加：prefill（`computed_prefill_tokens/prefill_s`）、plain decode、
MTP decode（必须同报接受率与 token/轮）、聚合并发。上限来自调研 §2。

| 指标 | 现在（当前 build 实测） | P0 出口 | P1 目标 | 线（调研 §2） |
|---|---|---:|---:|---|
| prefill C1，≤8K | **1,208** | ≥1,350 | **≥1,800** | 8,560（INT8-TC）/ 5,270（FP16） |
| prefill C1，64K | **1,075** | ≥1,150 | **≥1,500**（vLLM 同机 1,435–1,536） | 6,900（含二次项） |
| prefill C1，141K | **826** | ≥860 | **≥1,000** | ~1,300（含二次项，按 INT8 线） |
| MTP3 decode，4K C1 | **96.6–99.7** | ≥110 | **≥140** | 179（rank0）/ 221（均衡） |
| MTP decode，64K 长输出 | 56–61 | ≥65 | **≥85** | 140（108K 口径） |
| plain decode 聚合，4K C8 | **169.5** | — | **≥260** | ~296（权重摊平） |
| 并发 × 上下文 | C4×262K 撞显存 | 记录精确边界 | **C4×262K 可跑** | 4-bit key 平面后 4.1 GB/rank |

P0 不承诺翻倍；P0 的作用是**把"该不该换 artifact / 该不该接受 INT8 行 scale 的数值代价"钉死**，
避免 P1 押在错误路线上。**—— 已完成：不换 artifact；INT8 立场取分层（先 MLP+out_proj）。**

**夜测后的两个修正**（数据见 p0-night 文档 §2）：
- 上表"现在"列来自对活服务的实测（thinking 开）。夜测 harness（thinking 关、TP4、固定 fixture）
  下同一条路线是 **prefill 1,221、MTP3 每流 131.8**；趋势与结论一致，但**两套数字不得混用**。
- **单流 decode 的达成率不是调研说的 ~80%，而是 45–50% 带宽**（剖面：每轮 37.9 ms、每卡 GPU busy
  30.0 ms、每卡 5.03 GB 权重 → 168 GB/s ÷ 375 GB/s）。decode 上限不变，但**空间比调研估的双倍**。

---

## 3. 四条前置纪律（不遵守就无法判定）

1. **数值立场（已定，2026-11-27）：分层接受。** `w4_cublas_prefill.h:23-30` 写清了代价：cuBLAS
   在整个 K 上归约，看不见 group-64 → **权重每行 1 个 scale、激活每 token 1 个 scale**；
   实测相对 L2 = 9.7e-3–1.1e-2（最差张量 1.5e-2）。分步 ppl（`w4_cublas_prefill.h:33-42`，
   pp4096/3090）：**先开 MLP + out_proj（+0.072%、FFN 1.54×）；attn/GDN 输入投影再 +12%
   需再付 +0.084%，先在本地 1M 语料 + held-out 复核后才开**。
   这与现有立场一致（生产已接受 `--kv-dtype int8` 与 `--tensor-parallel-prompt-partials int8`）。
   分支 B（保 group-64，重标定 MMQ 的 Turing tile，无数值代价）仍是默认备选，
   一旦 ppl 复核不过就切过去。
2. **工件自由度（已定）：可以换模型 / 换量化。** 代价是每次比较必须带质量证据：
   固定题集（GPQA 或固定题）+ 固定 NIAH（`ORCHID=493817; COLOR=COBALT`）+ ppl。
   本机已备：**同模型不同打包**的路——本地就有生产模型的 HF 源
   `qwen3.8-27b-merkyor-coder390/FP8`（32 GB）；转换用
   `/public/llm/venv/sm75/bin/python`（torch 2.13.0+cu130；默认 `python` 无 torch），
   配方 `--recipe qwen3_8_27b`（即 q4/q5/q8 混排，就是 11-15 那份被删工件的配方），
   白天可 `--device cpu` 不干扰生产。快探路可用盘上现成的 row-split `q4_k_m-v3`。
3. **artifact 身份必须进表。** 不同 artifact（q4lynn / q4_k_m / nvfp4）字节数不同，
   decode 上限随之变；本机已有 4 组互不相容的基线。每次比较的标题行必须写
   `artifact + KV dtype + spec + split + profile-keys-digest`。
4. **profile 抖动先量化再改路由。** 同一 build 两次标定已在 11 个 key 上不一致
   （`docs/performance/tesla-t10-ceiling-survey-2026-11-27.md` §3.5）。
   规则：**候选间实测差 <5% 的 key 不许当结论用**；P0-5 顺手加一个"两次标定 diff 为空"的 CI 检查。

---

## 4. P0 — 决策型，1 周内，零或极小代码改动

| # | 做什么 | 入口 | 判定 | 若失败 |
|---|---|---|---|---|
| **P0-1** | **row-split 工件 A/B**：`q4_k_m-v3`（row_split_k128_v1，17.84 GB）与 `q4lynn`（GGUF）在当前 build、同一 profile、同一 fixture 上对跑：8K/64K/141K prefill × {MTP0, MTP3} × C1/C2；并跑一次 ppl（1M corpus）。**两个方向都要测**：11-15 的数据里 q4_k_m 的 prefill 呶一点（1008 vs 865 @64K）但 MTP3 decode 差很多（4K 59.9 vs 94.8），**而它字节更少 → 不对**。必须把接受率、token/轮、`q6_head`/`q8_ksplit`/proposal head 的路由归因清 | 无代码；启动行加 `--prefill-cublas --prefill-chunk 4096`；日志 `profiles/bench/t10-plan-20261127/` | 只允许可证明的单侧结论：例如 "prefill 用 row-split、decode 用 q4lynn" 或反之。**任何一侧 decode 回退 >5% 就不允许整体换 artifact** | 结论同样有效：它证明 118 TF/s 那条路在 T10 上也救不了 GGUF，P1-1 直接选分支 B |
| **P0-2** | **补 q4lynn MTP3 decode 的 kernel 级 profile**（当前唯一缺的关键证据） | `--spec mtp --draft-tokens 3`，C1，`nsys profile --cuda-graph-trace=node`；脚本参考 `profiles/bench/t10-optimization/nsys_ninfer_t10.sh` | 每个投影 GEMV 报 **实测 GB/s**；每类 TP 交换报 **实测 µs**；GDN verify / small-T attention / 采样 报 ms/轮 | 若单流已 >90% 带宽 → decode 侧只留通信与份额两项，P1-4 降级 |
| **P0-3** | **零代码参数批**（每项两轮交错）：`--prefill-chunk {2048,4096,8192}`、`--draft-tokens {2,4}`、份额 `--tensor-split`（只允许在 row-split 工件上扫：GGUF 上非均匀分片会撞 CUDA Graph 捕获，见下方约束）、`--tensor-parallel-prompt-partials {bf16,int8}`、`--tensor-attention positions`、`--mtp-attention-window {2048,4096,8192}` | 纯 CLI（已写成 `profiles/bench/t10-plan-20261127/run_night.py` 的 A/C 块）。**份额硬约束**：`--tensor-split` 接受任意正相对权重（`src/product/tensor_split_options.h:18`），但生产启动行自己写着 "C4 CUDA Graph 要求整 128-row GGUF shape；非均匀分片会在捕获时失败" → 份额扫描在 row-split 工件上做（点 C4/C5/E3），GGUF 上只补一个点证实约束（C6）；份额点在 C1 与 C2 分别做 | 固定 NIAH 仍为 `ORCHID=493817; COLOR=COBALT`；committed wall 更好才留 | 记录成 T10 的参数表（本身就是交付物） |
| **P0-4** | **`--spec dflash2` 首测**（本机从未测过；同机 vLLM 侧 DFlash2/7 decode 190–235 vs MTP4 104–126）。**不需下载**：草稿权重已在盘上（`qwen3.8-27b-merkyor-coder390/FP8/DFlash2-FP8/`，2.3 GB），且现成工件 `qwen3.8-27b-coder390-nvfp4-w4a4-mtp-dflash2.ninfer` 已带 DFlash2 分量 | 直接对那个工件跑 `--spec dflash2 --draft-tokens {3,5,7}`；`configs/qwen3.8-27b-dflash2.ini` 是 24 GB 卡的参考配置（rk4v4 / 192,512）；自己转则 `--components text,mtp,vision,dflash2 --source dflash2=DIR`（`tools/convert/__main__.py:203-207`） | 完整轮次 + 接受率 + token/轮 + **答案质量**（固定题集），不接受只看 tok/s | 若 DFlash2 慢，则 P2-2 取消，改投"更小/更快的 proposal head" |
| **P0-5** | **给 capacity 日志加"每 rank 每 token 字节"与 rank 分解**（现在只有 weights / state / workspace 总量，份额优化无法验收） | `src/serve/operational_log.cpp:590,598`（`capacity` 行与 `device N` 行） | 输出 rank0 与其余 rank 的 per-token 读字节、以及 head/MTP/嵌入/vision 的占比 | — |
| **P0-6** | **prefill-chunk 的解码停等代价**：`w4_cublas_prefill.h:55-70` 记录 4096 chunk 会停并发流 ~1.5 s（3090 口径）；T10 上要重测并决定 C2 下的默认 chunk | `src/runtime/engine/engine_core.h:2549,2608`（`advance_prefill` 一次 = 一个 chunk）+ 生产在用的 `--decode-rounds-per-prefill`、`--prefill-stall-budget-ms` | 报 (chunk, C2) 下的 per-lane decode 与聚合 prefill 折衷表 | 若停等不可接受 → 默认 chunk 2048，P1-1 收益打折 |

**P0 出口物**：一张 `profiles/bench/t10-plan-20261127/summary.md` 对比表 + 一段结论
（选定 artifact、选定数值立场、选定 chunk/split/partials、选定 spec 后端）。

---

## 5. P1 — 主攻，1–2 周一个分支

**夜测后的执行顺序（主 KPI = 并发聚合吞吐）**：

1. **P1-0（新，剖面直接指出）TP 交换**：`tensor_parallel_peer_flags_kernel` 占 decode 轮内 GPU 时间
   **21.8% = 6.6 ms/卡/轮，512 次启动/轮（均 51 µs）**。入口 `src/core/tensor_parallel.cu`。
   目标：把每轮交换启动数降一个量级（每层一次、或融进 reduce），**预期 decode +15%以上**。
2. **P1-4.0（新）查 C2 这一档的 CUDA Graph 命中**：聚合 MTP3 C1 131.8 → C2 **134.0（+2%）** → C4 246，
   而 plain decode 是 50.7→94.2→163。C2 不涨极其反常，候选是 batch-2 的 graph profile / `t2_i8_small/*`
   路由（就是那批拖动 key）。入口 `src/models/qwen3_5/program/graphs.cpp:357-378` + 服务日志里的 graph/eager。
3. **P1-1 分支 A-on-GGUF**（已定）：同模型 row-split 实测 prefill +22%（64K）/+27%（8K），
   但 MTP3 decode −39% → 不换 artifact，而是把 GGUF 行**每 chunk 物化成 int8 + 行 scale** 喂现成 cuBLAS 路。
4. **原 P2-2（DFlash2）提前到 P1**：同 artifact 上 dflash2/7 **75.0 vs MTP3 42.5（+76%）**，9 个草稿回落到
   48.7 → 拐点在 7。草稿权重已在盘上，`--components ...,dflash2 --source dflash2=DIR`。
5. P1-2（搬数融合）→ P1-3（交换阀值重标）。

**降级项**（剖面否掉的推测）：GDN 串行递推与 state copy 在 decode 轮里只呰 ~2.7%；
small-T attention 在 8K 下 2.5%。它们仍是并发路径的候选，但不再是"最大靶子"。

### P1-1 prefill 的 GEMM 覆盖率（按 P0-1 的立场二选一）

| 分支 | 做什么 | 入口 | 预期 |
|---|---|---|---|
| **A（接受行 scale）** | 把 A8/cuBLAS-INT8 家族覆盖到 **全部** dense 投影；若 P0-1 选了 q4lynn，则新增 "GGUF q4_k/q5_k/q6_k/q8_0 行 → int8 + 行 scale 平面" 的物化 kernel，接进现有 route（cuBLAS 侧一行不改） | `src/ops/linear_swiglu/q4cublas/{w4_cublas_prefill.cu,cublas_prefill_gate.cpp}`、`src/ops/linear_swiglu/q4a8/*`、`src/ops/attn_input_proj/`、`src/ops/gdn_input_proj/`、`src/ops/linear/gguf/ggml_bridge*.h` | 残留 A16 的 28% 与 GGUF 的 64% 迁到 111–118 TF/s → **prefill +35～60%** |
| **B（保 group-64）** | 把 vendored MMQ 的 **Turing tile 组合**按 56 SM / 64 KB smem 重标定（`J`、`K` 分片、`MMQ_ITER_K`、寄存器/占用），必要时加载期 repack 成 N-major | `third_party/ggml-quants/src/ggml-cuda/{mmq.cuh:195 turing_mma_available,mmq-load-tiles.cuh,mmq-config-ampere.cuh}`、`src/ops/linear/gguf/gguf_linear.cpp`；参考上游 llama.cpp 的 `MMVQ_PARAMETERS_TURING` 调参 | `mul_mat_q` 从 ~35–45% → ~60–70% INT8-TC → **prefill +30～50%**，**无数值代价** |

两个分支的判定一样：**逐 shape 记录残留调用的 `(N,K,T,dtype)`，只对实测胜出的 shape 开 gate**
（历史上"算子快了整机慢了"发生过多次）。

### P1-2 GEMM 之外的搬数（低风险，先做）

`store_fp32_epilogue`（5.3%）+ `quantise_tokens_to_int8`（3.9%）+ 权重 int8 化（3.4%）+
`store_plane_*`（1.4%）≈ **14% 的 prefill 时间在纯搬数**。
入口：`src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu` 的 store epilogue、
`src/core/tensor_parallel.cu` 的 reduce kernel（把 partial 的舍入/量化并进去）。
预期 **+6～10%**，代价：求和顺序改变 → 必须声明非无损 + ppl 复核。
注意 `w4_cublas_prefill.h` 已记录 **"dequantise 与 GEMM overlap 已试过且更差"（:87-105）**、
**"更大 tile 预算已试过且被 workspace 吃掉"（:81-86）** → 不要再提这两条。

### P1-3 通信（等 P0-2 的数字，别提前优化）

调研 §2.3：交换是每轮 3.4 ms 固定开销的主体（128 次 × 20–30 µs）。
入口：`src/core/tensor_parallel.cu`（band 表 1725–1785、`measured_copy_bandwidth` 1188）、
`--tensor-parallel-transport`。动作：(i) 本机门限重标（PIX 12.7 / PHB 9.9 GB/s，两档）；
(ii) projection→packet→sum/RMSNorm 融合（V100 侧 `src/ops/kernel/allreduce.cuh:86-183` 的机制）；
(iii) rank 排序贴 PIX 亲和（把通信最重的两 rank 放 0/1、2/3 内部）。
预期 **decode +4～8%**。判定：`tools/tp_exchange_bench.cu` + 启动自测表 + 整请求，
**≥3 个尺寸两轮交错都更好** 才改门限（探针抖动本身就有 2×）。

### P1-4 并发边际成本（最大的可回收面）

调研 §2.3：每加一条流的边际 8.9 / 4.8 / 2.0 ms，而该流自身工作量只有 ~0.4 ms。
设备侧已经是**一次**批处理调用（`src/models/qwen3_5/program/decode.cpp:700` →
`execution::ordinary_decode_batch(lanes.size())`；图按 batch size 捕获，
`src/models/qwen3_5/program/graphs.cpp:357-378`），**所以成本在内核内部**，按嫌疑排序：

1. **GDN 的 state fork/copy**：每 lane 每轮都有 `state_source_slots`/`state_destination_slots`
   （`decode.cpp:668-670`），每卡每序列 37.7 MB → 至少 0.2 ms/条；能否就地推进、
   把 copy 变成仅在 rewind/分支时才付？（`src/core/linear_attention_state.cpp`、
   `src/ops/linear_attention/gated_delta_net/recurrent.cuh`、`gdn_replay_records.cpp`）
2. **GDN verify 的串行递推**：抄 1Cat 的形状——CTA 先把 T 步的 L2 归一/门控/V 切片算进 smem，
   再让串行段不等 HBM（`1Cat-vLLM/csrc/sm70_turbomind/ops/gdn_verify_sm70.cu:1-13`，
   KD=128、TMAX=8，恰好对得上本模型的 128 key_dim）。
3. **small-T attention 按 lane 而非按 (lane×头) 铺开**：`.../causal_cache/int8/small_t*.cuh`、
   `bf16/small_t_sm75.cuh`（profile 键 `attn_i8_small/h24/*` 正是抖动的那批）。
4. **采样与 host 往返**：每轮 `device.synchronize()`（`decode.cpp:706-711`）+ 逐 lane 采样；
   试 greedy/batch 采样与双缓冲提交（`--concurrent-prefill` 已在用，别重复）。

预期：边际 2–9 ms → **≤1 ms**，C8 聚合 169.5 → **260+**；判定用 C1/C2/C4/C8 矩阵
并确认图命中（不是 eager 回退）。

---

## 6. P2 — 结构性（P0/P1 结论出来后再排）

按主 KPI，**P2-5（mixed batch：prefill chunk 与 decode lanes 同批）是 P2 首位**——
它是"并发下聚合 prefill"唯一的上台阶方式（现在 64K C2/C4/C8 聚合 prefill 恒定 ~1,005）。

| # | 项 | 何时做 | 备注 |
|---|---|---|---|
| P2-1 | decode 单算子寄存器/指令调度（**不是再搬打包布局**） | P0-2 显示某类投影 <70% 带宽时 | QPN 已搬三轮：60.5 vs 默认 67.6，K split / fragment 共享都回退（`tesla-t10-turing-qpn-stage3-2026-11-15.md`）。先单算子 oracle：`tools/{w4a8_gemm_probe.cu,w4a8_inner_loop_probe.cu,w4a8_marlin_probe.cu,t2_a8_tile_probe.cu}` |
| P2-2 | DFlash2 drafter 上 T10 | P0-4 显示 token/轮 ≥3.2 且质量不掉 | 配套参考 `1Cat-vLLM/csrc/sm70_turbomind/ops/dflash2_fp16_m8_sm70.cu`（FP16 权重 + 独立 K 分区 FP32 累加） |
| P2-3 | 混合 TP2×PP2（把 all-reduce 关在 PIX 对内） | P1-3 证明跨 PHB 是主因 | 新功能面大：`src/models/qwen3_5/program/planning/startup.*`、`src/core/stage_link.cu`；vLLM 侧已支持 TP/PP/混合（`vLLM-2080Ti-Definitive/launcher.sh`） |
| P2-4 | 4-bit key 平面（`rk4v4`/`k8v4`）打开 C4×262K | 需要"长上下文 + 并发"时 | KV 从 8,448 → ~4,100 B/token/rank；C4×262K = 4.1 GB/rank 可跑；`src/ops/kv_cache/{d256_profile.h,int8_g64_codec.cuh}` |
| P2-5 | 跨请求 prefill 合批（mixed batch：prefill chunk 与 decode lanes 同批） | 单请求 prefill 已 ≥1,800 之后 | 现在 64K C2/C4/C8 聚合 prefill 恒定 ~1,005；这是聚合 prefill 唯一的上台阶方式 |
| P2-6 | 上游回灌：T10 device profile（125 keys）+ SM75 tier 分歧 | 任何时刻，小贡献 | 上游 `ninfer-all/src/runtime/engine/device_profiles.json` 至今没有 T10 条目 |

---

## 7. 明确不做（都带证据，防止重复劳动）

| 不做 | 证据 |
|---|---|
| 以现状继续投资 SM75 Marlin 原型 | 595（marlin）/ 1012（j128）对 MMQ 912 tok/s【文档 11-15】；`ggml_marlin_sm75.cu:1-3` 自述无 repack、4 warp/J=128/无多 stage。**要么先 repack，要么停** |
| **为了 prefill 换 artifact** | 同模型 row-split 实测：prefill +22%/+27%，但 MTP3 decode **−39%**、C2 聚合 −14%【夜测 E0–E4 vs A0/B0】 |
| **非均匀 `--tensor-split`** | row-split 上 prefill **1555 → 169**（−89%，整数份额 3,4,4,4 也一样），只换回 +3% decode；GGUF 上反而 −3.2% decode【夜测 C4/C5/C6/F4】 |
| **把 GDN 串行/state copy 当 decode 主瓶颈** | decode 轮内 GDN 合计 **~2.7%**（剖面带 6 轮全 4 卡 kernel 记录）【夜测 §2.2】 |
| QPN 第四轮（布局/包装层） | 三轮已停在 60.5 vs 67.6；stage3 报告自己写"应转向单算子寄存器/指令调度" |
| 更大 cuBLAS tile 预算 | `w4_cublas_prefill.h:81-86`：6,822 µs vs 7,025 µs（在 10% 抖动内），且 workspace 破 1.1 GiB |
| dequantise 与 GEMM overlap | `w4_cublas_prefill.h:87-105`：每种 block 数都比不 overlap 差 |
| 搬 V100 的 `m8n8k4` / tile 常量 / NVLink 门限 | T10 上 `m8n8k4` = 11.30 TF/s = `m16n8k8` 的 **12.7%**【实测1127】；线程/SM 只有 1024（V100 2048）；PIX/PHB 两档带宽 |
| 把 sm80 内核改 arch 号搬来 | `cp.async`/`m16n8k16`/`m16n8k32`/`.tf32`/`mbarrier`/`redux.sync.f32`/`stmatrix` 在 sm_75 编译期失败（调研引用的 §3 逐条 ptxas 实测） |
| 在长上下文注意力上找 prefill 瓶颈 | 141K 的 826 tok/s 与"纯算术预测 770"吻合 → 注意力内核效率不亏（调研 §0.4） |
| 抬 `--tensor-split` 之前不改 capacity 日志 | P0-5：没有 per-rank 字节分解就无法验收份额收益 |

---

## 8. 度量与验收协议（每个 P 项都要走）

沿用 `docs/performance/methodology.md`：`--no-prefix-reuse`、greedy、CUDA Graphs、固定 fixture 与 seed，
每轮请求带唯一 marker（本轮实测已用此法，`prefix_cache_hit_tokens 0` 全部成立）。

1. **算子级**：新/改 GEMM 过 FP64 oracle、guard bytes、只读输入检查
   （仿 `tests/ops/linear/test_gguf.cpp`、`ninfer_w4_cublas_prefill_test`）。
2. **通信级**：`tools/tp_exchange_bench.cu` + 服务端启动自测表，≥3 尺寸 × 两轮交错。
3. **整请求**：8K / 64K / 141K × {MTP0, MTP3(, P0-4 选中的后端)} × 两轮交错；
   固定 NIAH 响应必须仍为 `ORCHID=493817; COLOR=COBALT`；
   输出 ID 变了就记"改变计算关联 + 分叉位置"，不许称无损。
4. **并发**：4K C1/C2/C4/C8 + 64K C1/C2；聚合与 per-request 分开写；确认图命中。
5. **质量**：ppl（1M corpus）+ 至少一个题集；A8 路线必须引用 `w4_cublas_prefill.h:33-42`
   的分步 ppl（+0.072% / +0.156%）作为对照口径。
6. **显存**：报每 rank 峰值与 `capacity |` 行；触及 16 GiB 的用例必须给"能加载 + smoke 通过"证据。
7. **只有 1–6 全过**才写 profile 报告并改默认。任何一项回退 → 实验开关默认 off，
   并在报告里保留负结果。

报告固定表头：`artifact | KV dtype | spec+window | split | profile digest | chunk | partials | C`。

---

## 9. 排期与依赖

**机器窗口（已定）：白天只读，夜里接管。**
- 白天（不重启生产）：读 `token_usage` 日志序列、核对 artifact 头/布局、
  用 `/public/llm/venv/sm75/bin/python -m tools.convert --recipe qwen3_8_27b --device cpu`
  转 row-split 工件、写脚本与汇总表、算 roofline/字节表。
- 夜里：停 8123（记 PID、启动行、`/proc/<pid>/environ`）→ 独占跑 A/B →
  **恢复原启动行**（见 `/public/llm/ninfer-qwen3.8-27b.sh`）。
- 铁规：每轮只改一个变量；每次停/起都把 profile digest 写进日志；夜里收尾必须确认
  生产实例回到原参数且在健康应答。

```
第1周  P0-2(decode nsys) ─┐
       P0-1(artifact A/B) ─┼─→ P0 出口评审（1 页：artifact / 数值立场 / chunk / split / spec）
       P0-3(参数批)       ─┤
       P0-4(dflash2)      ─┤
       P0-5(capacity 分解) ─┘   ← P1-3/P1-5 的验收前提
第2–3周 P1-4 并发边际（首位）；并行 P1-1 分支 A（FFN 先行）+ P1-2
第4周   P1-3 通信（用 P0-2 的数字）
第5–6周 P1-4.2–4 收尾（GDN verify / small-T / 采样）→ C1/C2/C4/C8 主表复测
之后    P2-5 mixed batch 优先进，其余按 P0/P1 结论排序
```

关键依赖：P1-1 依赖 P0-1；P1-3 与 P2-1 依赖 P0-2；P2-2 依赖 P0-4；
**P1-4 不依赖任何人**（是唯一"现在就能开工且收益最大"的一项）。

风险与缓解：

| 风险 | 缓解 |
|---|---|
| A8 路线 ppl 代价被现场拒绝 | 分支 B 已备好（group-64 内提速），P0-1 的 ppl 数字一出就能立刻切换 |
| 换 artifact 导致答案风格变化被当成"质量退化" | P0-1 的判定里质量与性能分列；固定题集 + 固定 NIAH |
| 路由标定抖动污染 P1 的小收益 | §3 纪律 3；<5% 的差值不作采纳依据 |
| 交换探针 2× 抖动导致误判 P1-3 | ≥3 尺寸两轮交错；必要时改用 `tools/tp_exchange_bench.cu` 的多进程版 |
| chunk 变大后并发停等恶化 | P0-6 的折衷表；默认值保守（2048），只在 C1 场景给 4096 档 |
| 上游继续前进导致分叉漂移 | P2-6：把 T10 profile 与 SM75 tier 分歧回灌 `ninfer-all` |

---

## 10. 一页结论（如果只看一段）

1. **P0 已跑完**（35 点 × 两轮，两轮差 <1%）：**不换 artifact**（同模型 row-split 换不来
   prefill +22% 面 MTP3 decode −39%）；**`--prefill-chunk 4096` 与 `--draft-tokens 3` 就是最优**，不用动。
2. **prefill 的钱在"覆盖率 + 布局"**，已定量化：同模型 row-split 实测 1106→1352（64K）、→1556（8K）。
   拿这笔钱的方式是 **GGUF 每 chunk 物化 int8 嗂现成 cuBLAS 路**（P1-1 分支 A），不是换工件、
   也不是调 tile（tile 与 overlap 都已被前人写成负结果）。
3. **decode 的钱在 TP 交换 + GEMV 带宽**：剖面显示 `peer_flags` **6.6 ms/卡/轮（512 次启动/轮，
   轮内 21.8%）**，GEMV 只有 **45–50% 带宽**（不是调研说的 80%）。
   rank 份额与非均匀 split 都是死路（**−89% prefill 换 +3% decode**）。
4. **并发的头号线索是 C2 不涨**：聚合 MTP3 131.8 → **134.0** → 246，plain 50.7 → 94.2 → 163。
   先查 C2 的 graph profile 命中；GDN 串行/state copy 在轮内只占 **2.7%**，不是最大靶子。
5. **DFlash2 已实测：同 artifact +76%**（dflash2/7 75.0 vs MTP3 42.5），**9 个草稿会回落到 48.7
   → 7 是拐点**；草稿权重在盘上，下一步是进生产 artifact。
6. **长输出的衰减在接受率不在 KV**：64K/128K 短窗口 decode 仍 111–120，而长输出只有 56–61
   → 用 `--decode-tokens 2048` 的点坐实。
7. 所有 V100/1Cat 的东西按调研 §6.3 的清单搬：**机制进、指令和常量出**。

---

## 11. 今晚（2026-11-27 夜）的执行清单

**已于 18:20–19:55 执行完毕**（两遍：`night.sh` 27 点 + `night2.sh` 修正剖面/A3/F 块；
结果在 [`tesla-t10-p0-night-2026-11-27.md`](tesla-t10-p0-night-2026-11-27.md)）。
两个工具缺陷当场修了（PROFILE 从环境继承了 `PORT=30141`；nsys `--delay` 使剖面全空）。
唯一没测成的点是 `A3-partials-bf16`（驱动脚本参数组装 bug，已修），明晚补。

**已定的运维决策**：① 实验构建另建 `build-plan/`，不碰线上 `build/apps/ninfer-serve`
（已编好，见下表）；② 窗口 **18:00 开工，23:00 前必须恢复生产**；③ 停机直接 kill（夜间无流量）；
④ 质量闸 = **GPQA + 固定 NIAH + ppl**，GPQA 用仓库现成的 `eval/` campaign
（`run_qwen3_8_27b_nvfp4_gpqa_budgets.sh` + `eval/configs/qwen3_8_27b_nvfp4_gpqa_budgets.yaml`，
dataset 从 modelscope 拉）。

**两个运维事实**（本次查到，必须记下来）：
- 线上二进制 = `build/apps/ninfer-serve`（`/public/llm/ninfer-qwen3.8-27b.sh` 直接 `exec`），
  所以任何就地重编都会在下次重启时静默换掉线上版本 → 这就是走 `build-plan/` 的原因。
- 当前实例（PID 900315）**挂在 `/dev/pts/0`**：stdout/stderr 只在终端里，没有落盘日志；
  那个 SSH 会话断开就会把它带走。`run_night.py` 的 restore 用 `setsid nohup` +
  `>> /public/llm/ninfer-qwen3.8-27b.log`，顺手修掉这个隐患。

**已完成的白天准备（只读，没停服务）**：

| 产物 | 位置 | 状态 |
|---|---|---|
| 同模型 row-split 工件转换 | `coder390-fp8-to-q4q5-proposal-v2.ninfer`（日志 `profiles/bench/t10-plan-20261127/convert-q4q5.log`） | **完成（454 s）**：18.20 GB、1124 对象、**439 个大张量全部 `row_split_k128_v1`**（q5 7.54 + q4 7.39 + q8 3.20 GB），带 `proposal/head`（131,072 行）。来料就是生产模型的源（`qwen3.8-27b-merkyor-coder390/FP8`），**只差打包** |
| GPQA campaign 环境 | `eval/.venv`（日志 `profiles/bench/t10-plan-20261127/eval-venv.log`、`eval-venv2.log`） | 第一次装**失败**：`evalscope` 的 `needle-haystack` extra 带进来的 `word2number` 在腾讯镜像上 **sha256 与索引声明不符**（`ERROR: THESE PACKAGES DO NOT MATCH THE HASHES`）。GPQA 不需要三个 extra，改装干净的 `evalscope==1.10.0`（正在跑） |
| 实验构建 `build-plan/` | `build-plan/apps/ninfer-serve`（日志 `build-plan-configure.log`、`build-plan.log`） | **已编好**（1345/1345，47 min，1 warning），与线上同参（`Release` + `CUDA_ARCHITECTURES=75` + `-O3 -DNDEBUG`） |
| 夜间 A/B 驱动（27 点、5 块、可断点续跑） | `profiles/bench/t10-plan-20261127/run_night.py` | 就绪（`--list` / `--block A` / `--dry-run`） |
| P0-2 decode 剖面脚本 | `profiles/bench/t10-plan-20261127/p0_2_decode_profile.sh` | 就绪（`--cuda-graph-trace=node`，窗口落在 decode） |

**一个必须写下来的版本事实**：线上 `build/apps/ninfer-serve` 的 mtime 是 **今日 10:59**，而 HEAD 是
`79b71011`（11:11）—— 即**线上 binary 比 HEAD 旧**，两者二进制不同。
所以：今晚的主表用 `--serve prod`（与调研里所有实测同一个 binary，delta 有效）；
想顺便量“11-27 上游 merge 本身有没有移动曲线”，就多跑一轮：
`python3 profiles/bench/t10-plan-20261127/run_night.py --block A --serve plan --output profiles/bench/t10-plan-20261127/matrix-plan`。
任何代码改动（P0-5、P1）都从 `build-plan/` 开始，胜出再提升为线上 binary。

**夜里顺序**（18:00–23:00；每个点 ≈ 启动 1–1.5 min + 测量，8K 点 ~1 min、64K 点 ~3 min，
全 27 点一轮 **≈ 1.5 h** → 可以跑两轮，第二轮用 `--output .../matrix2` 以绕开驱动的
"已有 result.json 就 SKIP"）：

```bash
cd /public/src/ninfer-t10
# 0) 先看两个后台任务收尾（没完成也不影响后面）
tail -2 profiles/bench/t10-plan-20261127/eval-venv2.log
tail -2 profiles/bench/t10-plan-20261127/build-plan.log
# 1) P0-2：先拿缺的关键剖面（~4 min，自己不碰 8123，但需要独占 GPU）
bash profiles/bench/t10-plan-20261127/p0_2_decode_profile.sh
# 2) P0 主表（它会自己 kill 8123，跑完用原启动行 setsid 重启）
python3 profiles/bench/t10-plan-20261127/run_night.py --block AEB   # 参数批 + 同模型 row-split + 并发主表
python3 profiles/bench/t10-plan-20261127/run_night.py --block CD     # q4km 参考 + DFlash2
python3 profiles/bench/t10-plan-20261127/run_night.py --output profiles/bench/t10-plan-20261127/matrix2  # 第二轮交错
```

**新工件带来的上限变化**（必须写进今晚的表头）：均衡分片下每卡权重
20.11/4 = 5.03 GB → **18.20/4 = 4.55 GB**，所以 decode 带宽线从 74.6 → **82.4 tok/s（+10.5%）**；
叠加把 rank 0 份额削下来（E3），才可能碰调研 §2.2 的 74.6/60 与 82.4 之间的差距。
而它同时是唯一能走 118 TF/s INT8-TC 的同模型工件（除了 `q4_k_m-v3`，但那个换了模型）。

收尾必验：`curl /v1/models` 通、固定 NIAH 仍为 `ORCHID=493817; COLOR=COBALT`、
`capacity |` 行里的每卡字节与预期一致。

**明早的交付物**：`matrix/summary.md`（按 artifact/spec/C 分组，prefill・plain・MTP 三口径分列，
MTP 带接受率）+ 每个胜出参数一行结论。质量那三项（GPQA/NIAH/ppl）在选定 artifact 后的
下一个白天跑（它们需要完整题集，不适合夹在夜里参数扇描中间）。

---

## 12. P0 已执行完毕（2026-11-27 夜，6 个 session、51 个点）— 计划的四处变更

数据全在 [`tesla-t10-p0-night-2026-11-27.md`](tesla-t10-p0-night-2026-11-27.md)（两轮交错，
轮间 <0.3%）。P0 五项全部有关闭条件，因此 P1 可以直接开工。

**变更 1 — 新增最高性价比动作：生产 `--max-concurrency 2 → 4`（零代码）**
同一生产工件同一参数，只改并发上限：聚合 **131.5/134.0 → 245.9/246.4（+84%）**，每流 67.9 → 62.0（−9%）。
`--draft-tokens` 扫不出这个台阶（C4：d1 = 190.0、d2 = 228.3、d3 = 245.9 —— MTP 路上行/轮越多越好）。
**前置已补完**（夜测 §6，00:05）：C4 的 TTFT = **最差流 1.60 s**（C2 是 0.80 s → 代价 +0.8 s），
而且流式客户端独立测出聚合 **242.3 / 244.9**，与吞吐套件的 245.9 / 246.4 对上；burst 与间隔到达
无差异（无排队崩塌）→ **门槛过了**。建议 `--max-concurrency 4 --decode-rounds-per-prefill 1`
先灰度，用 §8 的协议验 TTFT/每流/聚合三口径。

**变更 2 — DFlash2 从 P2-2 提前，但降级为"单流杠杆"**
+68%（row-split 工件）与 +76%（nvfp4 工件）**互证**，但 **verify 行/轮 > 8 就塌 ~2.5×**：
C1 d7（8 行）135.8、C1 d9（10 行）51.2、C2 d3（8 行）104.6、C2 d5/d7（12/16 行）47.4/49.6、
C4 d1（8 行）**126.7**、C4 d3（16 行）75.8。MTP 路无此上限（16 行 = 245.9 最好）。
→ 现在可用策略 `drafts = 8/并发 − 1`；要用到并发上就得先修这个上限（**新 P1-6**）。

**变更 3 — 换 row-split 工件仍是否决，但理由换了（01:05 修正）**
decode C1 −39%（E1 80.4 vs A0 131.8）、C2 聚合 −15%（112.5 vs 134.0）仍成立。原来写的
“C4 聚合负标度”已被路由修复推翻（见下），但 row-split C4 = **111** 对生产 GGUF C4 = **246**
仍是 1.9× —— **GGUF 工件的 C2→C4 1.84× 标度本身才是难复制的那个性质**（新待查项）。
P1-1 因此**只走分支 A**（GGUF 按 chunk 物化成 int8 喂 cuBLAS），不换工件。

**变更 4 — 参数层面无油水，别再扫**
`--prefill-chunk 4096`、`--draft-tokens 3`、`--tensor-parallel-prompt-partials int8`（bf16 prefill −9.5%，
A3 已补）、`--mtp-attention-window` 8K 无差别、非均匀 `--tensor-split` 死路。P1 只在代码里。

**P1 执行顺序（覆盖 §5 的旧顺序）**

| 序 | 项 | 依据 | 入口 |
|---|---|---|---|
| 1 | ~~P1-0 合并 exchange~~ → **P1-0’ 把 push/await 融进生产者与消费者**；协议侧上限只有 **0.89 ms/卡/轮** | 探针（夜测 §5）：一趟 barrier = 6.85 µs、payload 只占 10%、**单 barrier+推整份是净亏**（19.5 vs 18.0 µs） | `src/core/tensor_parallel.cu`（epilogue 写 peers inbox）+ 消费者 kernel 开头 await；**不要改 exchange 协议本身** |
| 2 | ~~P1-6 定位 dflash2 8 行上限~~ **已定位并部分修复**：q4 `tokens<=16` 桶换 `SlicedR16T16W4S2`，>8 行配置 **+40~43%**（夜测 §9-10）；下一步是把 q5 也接进小 M 路（`XCols=16` 合法但从未被路由使用） | 剖面归因到 98%；K/M 两组各两轮，对照点 0~1% | `src/ops/linear/q5/q5_general.cu:118` + `q5_small_t_mma.cuh:156`；**注意对生产 GGUF 工件惰性**（decode 走 `mul_mat_q`） |
| 3 | P1-4.0 C2 聚合为何不涨（在 C4 之前先把 C2 的 134 解释清楚） | `graphs.cpp:357-378` 的 batch profile 命中、`t2_i8_small/*` 路由 | 同左 |
| 4 | P1-1 分支 A（GGUF 按 chunk 物化 int8） | prefill +22% 且 ppl 只 +0.072% | `w4_cublas_prefill.cu:432` 的 `is_row_split()` 闸 |
| 5 | P1-2 epilogue 融合（`store_fp32_epilogue` 5.3% + `quantise_tokens_to_int8` 3.9%） | 剖面 | `w4_cublas_prefill.cu`、`tensor_parallel.cu` |

**P1-0 重定价（本日 23:00 的探针，见夜测 §5）**：原本写的“3.3 ms 握手底噪可回收 +15%”不成立。
孤立探针（真实几何、Graph 里 130 次连发）显示现状协议只花 **18.0 µs/exchange**，其中 payload 只占
1.9 µs；协议侧能回收的上限 = 一趟 barrier 的 6.85 µs = **0.89 ms/卡/轮（+~3%）**，而最直白的
“单 barrier + 推整份偏量”反而更慢（19.5 µs）。生产的 30 µs/exchange 多出来的是**到达抖动**
（各卡非 sync GPU busy 差别 <1%，flags 时间 dev0 比 dev3 多 43% → rank0 到得最早等得最久）。
因此 P1 的期望值从 +15% 降到 **+3–8%**，且只能靠**算子融合**（push 进生产者 epilogue、await 进
消费者开头）而不是同步协议改写。

**运维补充**：夜间驱动 `run_night.py` 已扩到 55 点（A–J 十块），`night3/4/5/6.sh` 是可复用的
"补点 + 恢复生产"骨架。两个坑已记：失败点也会被 SKIP（须删点目录）；测量前必须等机器安静
（转换吃 23 核 + pi-lens 的 clangd 索引 8 核时 load 46，会污染 decode 的 host 暴露部分）。

**变更 5 — 并发杠杆比预估更大，线上已到 C8（01:40）**
原表只写了 C2 → C4。实测阶梯（生产工件同参数，各两轮）：C2 134 / C4 246（1.84×）/ C6 281 /
**C8 322（2.42×）**。代价：每流 62 → 41 tok/s；同时到达时最差车道 TTFT 1.6 → 3.8 s；KV 池自动缩到
701,888 token（每流份额 199K → 88K）。按既定 KPI（并发聚合）线上已提 C8，回滚只差一个数字
（`.bak-20261128-pre-c8` = 4、`.bak-20261127-pre-c4` = 2，其余逐行相同）。详见夜测 §11。

**新的头号待查问题**：为什么 GGUF-block 工件每翻倍并发能拿 1.5–1.84×，而 row-split 工件**修好 ≤16 行
路由之后仍然平坦**（C2 113 → C4 111）？这才是两个工件之间真正的差距，也是 row-split 的 prefill +22%
换不来并发收益的原因。入口：给两边各跑一份 C2 与 C4 的 nsys decode 剖面
（`profiles/bench/t10-plan-20261127/p0_2_decode_profile.sh` + `compare_decode_profiles.py`），
先看 row-split 那侧的 MMA kernel 是否互斥串行（若是，就是 grid/wave 调度问题，不是权重格式问题）。

**变更 6 — 并发差距的机理已定位，P1 顺序再排一次（02:45）**

`round_cadence.py`（从既有 `results.jsonl` 的 `spec_rounds` 反算，零 GPU 时间）给出：
所有工件 `tokens/轮` 都是 ~2.9，**所以聚合差 = 轮/s 差**。同 binary 同 16 行时 GGUF **10.1 ms/轮**，
row-split **23.2 ms/轮** —— 2.3× 正好是 246 vs 111 的全部差距；而 nsys 显示每轮 GPU 工作只差 7%。
即差距 = **固定每轮成本**，且在 eager 记账之外（依赖 launch 链 + 每投影两个 `dequantise_row_to_int8`
+ 引擎自报 `decode_host ≈ 8.4 ms/轮`）。GGUF 的轮随车道变便宜（16.4 → 10.0 → 7.7 ms）因为它贴近
带宽地板、固定成本被车道摊掉；row-split 的轮不随车道变便宜（22.5 → 23.2）。

由此：

1. **换工件否决再加一条硬的**：要追平线上并发，row-split 的固定每轮成本必须降 2.2×（22.5 → 10 ms），
   不是"改路由"这种量级。prefill +22% 在并发 KPI 下换不来。
2. **P1-0'（交换融合）升为第一代码杠杆**：线上 C8 整轮 7.7 ms，而 `peer_flags` 在稳态占轮 GPU 时间
   21.8%（P0-2）→ 融合掉 1–2 ms 就是 15–25% 聚合。位置 `src/core/tensor_parallel.cu`
   （push 进生产者 epilogue、await 挪到消费者开头），先用 `profiles/probe-20261127/t10_tp_barrier_probe.cu`
   定价（90 s，不停生产）。
3. **P2 的"draft 接受率"升为第二 decode 杠杆**：2.87 → 3.3 tokens/轮 = +15%，且不增加轮数。
   DFlash2 虽然单流快，但 8 行轮的节奏（26.0 ms）比 MTP3（16.4 ms）慢，并发下不划算。
4. **验收口径改掉**：任何 decode 改动必须先报 `round_cadence.py` 的 **ms/轮 + tokens/轮**，
   只报 tok/s 会被认为未验收（tok/s 混了节奏与接受率）。

新工具：`profiles/bench/t10-plan-20261127/round_cadence.py`（挖既有矩阵，无需 GPU）、
`scaling_profile.sh`（四份 C2/C4 × 两工件 nsys，带 EXIT 恢复生产）、
`p0_2_decode_profile.sh` 现支持 `CONC=N` 多车道剖面。

**变更 7 — P1-0' 被实测降级；decode 已到权重带宽线，P1-1 成为唯一大杠杆（03:35）**
block O：`--tensor-parallel-transport peer-read`（单趟 `whole` form）与线上 peer-write 的
**每轮毫秒完全相同**（C4 10.1 / C8 7.7），聚合 −2~5% → `peer_flags` 的 21.8% 是自旋等待计入 busy，
不在关键路径。P1-0'/P1-2 的交换融合**预期收益≈0**（详见夜测 §13）。
block P：C8 的 drafts 扫描 d2/d3/d4/d5 = 316-319 / **322** / 300-309 / 297 → d3 最优，
**参数面彻底扫完**（transport、adaptive、partials dtype、chunk、drafts、并发全部停在局部最优）。
**roofline**：C8 = 129.4 轮/s，每卡每轮读约 2.9 GB（常驻 19.19 GB 的约 60%）→ 374 GB/s，
等于探针实测的 375 GB/s DRAM 峰值；单流 C1 只有 133 GB/s（35%）。**decode 的代码杠杆用尽**，
剩两条非代码杠杆：每轮少读字节（量化 + 质量闸门）或每轮多接受 token（drafter 质量）。
**新的第一杠杆：P1-1 分支 A（prefill）** —— 单流 prefill 1,221 tok/s 只有 INT8 线的 14%，
GGUF 按 chunk 物化 int8 喂 cuBLASLt **TN**（118 TF/s，NN 只有 17.8），入口
`src/ops/linear/w4_cublas_prefill.cu:432` 的 `is_row_split()`。目标 +22%，与已测的 row-split 工件
prefill 数字一致（那条同时证明了 cuBLAS 路径本身没问题）。

**变更 8 — prefill 的预算表已量化；P1-1 拆成 A/B，B 已实测否掉（04:45）**
`prefill_profile.sh`（64K 同 prompt，两工件，四卡时间和）：GEMM 换 cutlass INT8 TN 快 **2.5×**
（75.3 → 30.3 s），但 attention（**19~24%**，每次 launch 29.7 ms）、`tensor_parallel_reduce_kernel`
（10.3%，33,840 次 × 0.46 ms）、GDN（~17%）**与工件无关**，所以 GPU 总时间只降 20.4%（190.2 → 151.4 s）
—— 与实测 prefill +18~22% 对齐。**P1-1A 的预期收益因此钉在 +20~25%**（不是理论的 4×）。
`NINFER_PROMPT_SPLITS=2/4/8` 让 64K/128K prefill **单调变差**（1,079.7 → 1,062.3；932.7 → 917.4）：
attention 的 splits 是代价模型算对的正解，**P1-1B 关闭**。
新基线：64K prefill 1,079.7 tok/s、128K 932.7（C1、MTP3、plan binary）。

**现在的杠杆顺序**：P1-1A（prefill GEMM 物化 + epilogue 融合，+20~25%，需要写代码）→
每轮少读字节（更狠量化，过 GPQA + NIAH + ppl）→ 每轮多接受 token（drafter 质量，+15% 量级）。
decode 的 kernel 工作和所有并发/交换参数**已经用完**（C8 = 374 GB/s ≈ 探针 375 GB/s）。

**变更 9 — P1-1A 第一次尝试失败并已回滚；正确形状确定为 int8 物化（06:25）**
`gguf_project` 里让 ≥512 token 的 gguf 乘积优先走"反量化成 BF16 + cuBLAS"：吞吐三档全 **+0/−0/−0**，
GPU kernel 总时间反而 **3.5×**（`mul_mat_q` 91,288 → 169 但被 `magma_sgemmEx_kernel<float,bf16,float>`
61,218 次 / 564,542 接替）。**SM75 上 cuBLAS 的 bf16 GEMM 不落 tensor core**；探针的 68–73 TF/s 是
**fp16**。已 `git checkout` 回滚并重建 build-plan。
下一步（P1-1A 第二次尝试）：在 `src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu` 里给
`materialise_weight` 加一个**读 ggml block 的 int8 解码器**（块布局见
`third_party/ggml-quants/src/ggml-common.h:330-373`），并放宽 `w4_cublas_prefill_supported()`
的 `is_row_split` / `scales != nullptr` / `weight.group == kGroup` 三项检查（GGUF 布局的 scale 在块内）。
验收：8K/64K/128K prefill 三点 + NIAH + ppl（这条路的数值代价是"把细粒度 block scale 折进每行一个
scale 的 int8 code"，即 q4_k 的 per-32 min/scale 要合并，**必须过质量闸门**）。

**变更 10 — P1-1A 第二次的落地顺序确定（两小步，别写反）**
读分派点后确认：**放宽 `w4_cublas_prefill_supported()` 一条谓词不够**。
`src/ops/wrapper/linear_add.cpp:285-328` 与 `src/ops/wrapper/linear_swiglu.cpp:258-262` 的
cuBLAS 分支都在 **q4/q5（row-split）的 qtype 分支内部**；GGUF 权重在 wrapper 里先被分到
`gguf_linear_add` / `gguf_swiglu`，**走不到**那个判断。所以要两步：

1. **`w4_cublas_prefill.cu` 加 ggml block 的 int8 物化**（`materialise_weight` 按 qtype 分派；
   `w4_cublas_prefill_supported()` 放宽 `is_row_split` / `scales != nullptr` /
   `weight.group == kGroup` 三项 —— GGUF 布局的 scale 在块内，`weight.scales` 是 null）。
   契约不用改：这条路的 int8 输出本来就只留**每行一个 `row_scale`**，源 block scale 全折进 code，
   所以 per-32/per-16 的粒度差异不是障碍。workspace 尺寸也已够（`n*k` 字节就是 w8）。
   块布局权威：`third_party/ggml-quants/src/ggml-common.h:330-373`。
   **按风险排序做**：q8_0（block 里就是 int8 + 每 32 一个 fp16 scale，**数值无损**）→
   q6_k（per-16 int8 scale × d，ql 低 4 位/qh 高 2 位的配对最容易写错，务必用 nsys+ppl 验）→
   q4_k/q5_k（per-32 的 scale 与 min 折进每行一个 scale，这才是真丢精度的那步，必须过质量闸门）。
2. **wrapper 分派 hook**：在 GGUF 分支里，按 `cublas_linear_add_family(w.k) != nullptr`（只覆盖
   down 的 17408/8704/4352 与 out 的 6144/3072/1536）+ `cublas_prefill_takes(family, t)` 宽度闸 +
   `w4_cublas_prefill_supported(w, t)` 先试 cuBLAS，再落回 `gguf_project`。注意分支里的
   `aligned_to(w.scales, 16)` 断言对 null scales 要跳过。

生产工件的相关张量分布（决定第一版的收益上限）：down_proj `(5120,17408)` = q6_k×26 / q4_k×23 /
**q8_0×9** / q5_k×7；o_proj `(5120,6144)` = **q6_k×49** / q8_0×9 / q5_k×7；gate_up `(34816,5120)` =
q4_k×42 / q8_0×9 / q5_k×7 / q6_k×7。**只做 q8_0 就能把 plumbing 端到端跑通且零质量风险**
（down 9/65 + out 9/65 ≈ 两族 14% 的量 → 预计 prefill +9% 左右）；加 q6_k 后覆盖 out 族 89%、
down 族 54%。验收一律用 8K/64K/128K prefill 三点 + NIAH + ppl，**并且必须看 kernel mix**
（§16 的教训：wall 会把 3.5× 的退化完全藏起来）。

**变更 11 — 变更 10 的步骤 1 已落（q8_0 物化），步骤 2 待写**
`w4_cublas_prefill.cu` 加 `materialise_gguf_q8_0_row`（每行一个 block，两趟：趟 1 的界只取块 scale
× `group_peak`，**不扫 code** —— Q8_0 的 code 本身在 ±127，块 scale 就是它的界，因此没有归约；趟 2
把 scale 折进 int8 code，每线程 32 字节走四次 8 字节 `uint2` 存），`materialise_weight` 按
`layout == GgufBlocks` 分派，`w4_cublas_prefill_supported()` 对 `GgufBlocks` 只放行
`GGUF_Q8_0 && k % 32 == 0`（块布局没有 per-64 scale 平面，`group` 也不存在）。
nvcc 编译链接通过（唯一真错是我把分派插在 `const auto n` 之前，改成 `weight.n`）。
**这条路现在还没有调用者**：步骤 2 是在 `src/ops/wrapper/linear_add.cpp:239` 的
`if (is_gguf(w.qtype))` 分支里，先试
`cublas_linear_add_family(w.k) != nullptr && w.n == 5120 && cublas_prefill_takes(*family, t) &&
w4_cublas_prefill_supported(w, t)` → `w4_cublas_add_launch(x, w, residual_out, ws, stream)`，
再落回 `gguf_linear_add`。该分支处 `policy` 与 `t = x.ne[1]` 都在作用域内（同一函数 228-241 行）。
注意 `w4_cublas_add_launch` 要求 x 是 [k,t] 的 bf16 且自带激活量化；q4 分支里那句
`aligned_to(w.scales, 16)` 断言在 GGUF 下要跳过（scales 为 null）。
验收仍是 8K/64K/128K 三点 + NIAH + ppl + **kernel mix**（期望看到
`cutlass_75_tensorop_i8816gemm_s8_128x128_tn` 顶替部分 `mul_mat_q`）。

诊断备注：该文件的 27 条 clangd error 是**改动前就存在**的环境类噪声（`Cannot find CUDA
installation`、`libdevice for sm_120a`，于是 `blockIdx`/`threadIdx` 全部未声明），行号落在既有 kernel
上；新增代码段零发现，nvcc 构建干净。 Related: [[sm75-cublas-bf16-no-tensor-cores]]

**诊断环境成因（第三次遇到同一批 blocker 才查到）**：`.clangd` 写的是
`--cuda-gpu-arch=sm_120a` + `--cuda-path=/usr/local/cuda-13.1`，本机不存在（装的是 /usr/local/cuda → 13.4 与 cuda-12.8；硬件 sm_75），
于是 clangd 对每个 `.cu` 都报 27 条 `Cannot find CUDA installation` / `libdevice for sm_120a` /
`blockIdx 未声明`。**不要在共享的 .clangd 里改**（别人可能在 Blackwell + 13.1 上）；本机用
`~/.clangd/config.yaml` 覆盖。判定 `.cu` 改动一律以 nvcc 构建为准（本轮 step 1/step 2 都 [N/N] 链接通过）。

**变更 12 — 步骤 1+2 在生产工件上可证明未触发**（重跑 Block R：8K/64K/128K = +0.1/−0.1/−0.1
**变更 12 — 步骤 1+2 在生产工件上可证明未触发**
重跑 Block R（binary 已含两步）：8K/64K/128K = **+0.1 / −0.1 / −0.1%**，decode 线不动。
剖面 `decode-gguf-q8.sqlite` 对控制 `decode-gguf-prefill.sqlite` 一行定案：
**`materialise_gguf` 启动 0 次、`cutlass`/`i8816gemm` 0 次、`mul_mat_q` 与控制一模一样 33,340 次**
（kernel 总时间 190,202 vs 190,674）。
这与 q4 小 M 修复在 GGUF 工件上"零 `a16_sliced` 启动"是同一类结果：**kernel 写对了、可达，
但分派条件没满足**。下一步四个检查全部零 GPU 成本，按便宜排序：
① 工件 JSON 里 q8_0 张量的 `layout`/`qtype` 字符串（决定 `QuantLayout::GgufBlocks` 那条判断）；
② `cublas_linear_add_family` 的 k 值表 vs TP4 实际分片的 `w.k`；③ `cublas_prefill_takes(family, 4096)`
宽度闸；④ `allows_cublas_prefill(policy)` 在该模型 policy 下是否为真。

**变更 13 — 检查 ① 判掉：工件字符串与 gate 期望一致，嫌疑收敛到 ②③④**
工件头（对象清单：`bindings/components/files/metadata/objects/provenance/uses`，张量在 `objects` 里，
`kind:"tensor"` 共 1,053 条）实测 layout/format 分布：
`layout` = `contiguous_le_v1` 679 / `gguf_blocks_v1` 263 / `row_split_k128_v1` 111；
`format` 含 `gguf_q6_k` 103 / `gguf_q4_k` 66 / `gguf_q5_k` 57 / `gguf_q8_0` / `q4_g64_fp16` 54 /
`bf16` 582 / `fp32` 96。q8_0 条目原文即 `"format":"gguf_q8_0","layout":"gguf_blocks_v1"`
——**正是 `QType::GGUF_Q8_0` + `QuantLayout::GgufBlocks` 的来源**，所以 ① 不是原因。
剩下三个都在代码里，零 GPU 可查：`cublas_linear_add_family` 的 k 值表 vs TP4 分片后的 `w.k`
（down 应为 4352、out 应为 1536，表里若只列 17408/6144 就漏了）、`cublas_prefill_takes(family, 4096)`
的宽度闸、`allows_cublas_prefill(policy)` 在该模型 policy 下是否为真。另注意 `w4_cublas_add_launch`
里若有 `w.scales != nullptr` 的隐含依赖（我只放宽了 gate，没查 launch 内部），那就是第四个更可能的死因。

**变更 14 — 诊断噪声修到 27 → 24（实测，不是论证）**
`.clangd` 的 `Remove:` 补掉 `-Xcompiler=* / -Xfatbin=* / -compress-mode=*` 之后，
`drv_unknown_argument` 三条**实测消失**（`lens_diagnostics source=lsp` 同一文件 27 → 24）。
剩下的 24 条是 `Cannot find CUDA installation` 的连锁（`cudaStream_t`/`blockIdx`/`threadIdx` 全部
"未声明"都由此而来），报错里仍写 `sm_120a`：**clangd 对同名 flag 以项目级 `.clangd` 优先**，
所以主机本地的 `~/.clangd/config.yaml`（`--cuda-path=/usr/local/cuda`、`sm_75`）压不过共享文件里的
`--cuda-gpu-arch=sm_120a`，而且改完要重启 clangd 才会重读。
结论：共享 `.clangd` 里那两行是**写给另一台机器的**（Blackwell + CUDA 13.1），本机想让 `.cu` 干净
只能改共享文件或让 CI 按 host 生成；这不是代码缺陷，**判定 `.cu` 一律以 nvcc 为准**
（本轮两次改动都是 `[N/N]` 链接通过，且新代码段本身零发现）。

**变更 15 — P1-1A 关闭（三次实测全为零/负），资源转 decode**
三轮尝试：① BF16 反量化 + cuBLAS（GPU 时间 3.5×，根因 SM75 bf16 不落 tensor core）；
② 步骤 1+2（`materialise_gguf_q8_0_row` + `linear_add` GGUF 分支）→ 8K/64K/128K = +0.1/−0.1/−0.1%，
kernel mix 显示 **0 次启动**；③ 再补 `parameters.cpp` 的 `GGUF_Q8_0` policy 升级分支（`--prefill-cublas`
其实一直在传）→ −3.4/+0.3/−0.0%，mix 仍 **0 次启动**、`mul_mat_q` 一字不差 33,340。
四个嫌疑（工件 layout 字符串、族表 k 值、标定带、launch 体依赖）全部排除。
**代码留着不删**（三次改动都是惰性的，对生产零影响；`0b3915d8`/`3e4dc204`/`c2a83af2`），
因为它们是这条否定结论的可复现证据。**不要再把 `--prefill-cublas` 说成"空开关"**：它的判定依据
（0 次启动）现在包含了"flag 已开 + q8_0 分支已补"这一档。
若将来重启此路，最低成本的第一步不是在 `integer_route` 里加分支，而是在 hook 处打一行命中计数
（`integer_route_pair` 的 `PartProjectionWeights` 分支 75-82 行**没有格式过滤**，若这两族以 part
形式到达则它们在补丁前就已升级 —— 卡点可能在 policy 层之下，或这两族根本不走 `linear_add`）。

**转向的两个 decode 杠杆（C8 已到 374/375 GB/s 带宽墙，只有这两条能动）**
1. **每轮少搬字节**：rounds/s × 每卡每轮 2.90 GB 就是墙。可试的梯度按风险排序：
   (a) 只把 **MLP gate/up + down + out** 里占字节最多的 q6_k→q4_k（先测 ppl，再 NIAH/GPQA）；
   (b) 已投产的 A8 分层接受正是此路的第一步。注意 `round_cadence.py` 是新验收口径：
   任何 decode 改动必须同时报 ms/round 与 tokens/round，只看 tok/s 会被轮数变化骗。
2. **每轮多收 token（drafter 接受率）**：现测 55–84%（短上下文）/ 62%（108K 稳态），2.9 tok/round。
   cadence 不变时接受率 62%→72% 即约 +15%。可试：draft 层权重从共享改为独立、DFlash2 drafter
   在 row-split 工件上的实测优势（+68% 单流）能否通过量化格式迁移到生产工件。

**变更 16 — decode 杠杆 ① 的实测收益表与分级（q4_K 前向量化器是唯一缺口）**
写路径现成（`tools/artifact/layouts.py:121` 把 `gguf_blocks_v1` 注册为合法 layout），
读侧只有反量化（`third_party/ggml-quants/src/ggml-cuda/dequantize.cuh`，llama.cpp `a25c9865`
的 vendor 只带 dequant）——**没有 `quantize_q4_K`，这是唯一缺的东西**。
按工件自己记录的 `bytes` 普查（块权重 18.41 GiB）：
`q6_k` 6.04 / `q4_k` 5.66 / `q8_0` 3.43 / `q5_k` 3.27 GiB。
用真实 bpw（q4_k 4.5、q5_k 5.5、q6_k 6.5625、q8_0 8.0）折算"降到 q4_k"：
q6_k 省 **1.90 GiB（9.5%）**、q5_k 省 0.59 GiB、q8_0 省 1.50 GiB，全部到 q4_k 省 **3.99 GiB ≈ 20%**。
C8 已贴 DRAM 墙（374/375 GB/s，见 [[t10-decode-c8-bandwidth-saturation]]），字节 ≈ 1:1 换成 rounds/s。
**分级（质量风险递增，一次一档，每档都过 ppl → NIAH → GPQA）**：
① `q6_k → q4_k`（+9.5%；先例充分——工件已有 5.66 GiB 的 q4_k，含 gate_up 42/65、down 23/65）；
② `q5_k → q4_k`（再 +3%）；③ `q8_0 → q6_k`（+3%，最温和的一档，8.0→6.5625）。
正确性对照办法：同形状的**既有 q4_k 张量**是 llama.cpp 量出来的，我的量化器对同一源权重
应当给出几乎相同的量化误差分布 —— 这是不需要外部工具就能自证的标准。
验收一律用 `round_cadence.py` 的 **ms/round + tokens/round**（tok/s 会被轮数变化骗）。

**变更 17 — 杠杆 ① 产完工件并过了验收：字节 1:1 假设被证伪，tier 1 不晋级（2026-11-29）**

**先修对照。** `validate_q4k.py` 那条 1.416 不是布局错，是**配错对象**：按 shape 抓"第一个
[5120,17408] 的 q4_k 对象"抓到的是 `text/layers/12/mlp/down`（`weight/000250`），而它比的是
layer 3 的源权重 —— layer 3 的 `down` 其实是 `gguf_q8_0`（`weight/000168`）。无关权重同形状的
相对 L1 就是 **1.416**（独立样本 √2 = 1.41421）。现在全部走
`tools/artifact/bindings.py`（`bindings` 名→对象、packed gate/up 与 qkvz 的 part 字节区间、
`logical_shape`、`uses` 活性），每行都带两条控制：**错层 1.39–1.42**（=独立基线）、**配对 0.05–0.10**。
另一条必须写进对照口径的是**参考精度地板**：`provenance.sources.base` 是 BF16（本机没有），
本机只有 FP8 再导出，所以工件自己的 `gguf_q8_0` 张量对 FP8 源就有 **0.063（MLP down/gate）/
0.047–0.049（attention key/value/output）** 的差 —— 这个地板压在**每一个**以 FP8 源为参照的量化误差上。
去掉地板、对 base 归一：llama.cpp 现成 q4_k = 0.0802（down）/0.0753（gate），
本仓库 `quantize_q4_k` = 0.0829/0.0828（落后 3.5–6%，即缺 `make_qkx2_quants` 那部分搜索），
**而 q6_k→q4_k 重量化 = 0.0827/0.0845 ≈ 与"从头 q4_k"同级** → 选路 B（在本仓库写块）成立：
只动 5.07 GiB 对象、其余逐字节不变，质量与路 A（llama.cpp 重新量 27B）打平，而 Q4LynnStyle 的
GGUF 本机根本不存在。顺带补了 `dequantize_q6_k`/`dequantize_q8_0`；q6_k reader 的配对值
0.051–0.064 正好落在同 role 的 q8_0 地板上，这就是它字节级正确的证明。

**工件。** `tools/convert/requant_blocks.py`：102 个对象 `q6_k → q4_k`（`text/layers/*` 全部投影，
`text/output_head` 那 0.971 GiB 留在 q6_k 因为它是 host 常驻），**18.743 → 17.149 GiB，省 1.594 GiB
（8.50%）**，写 207 s，产物 `qwen3.8-27b-coder390-q4lynnstyle-q8mtp-q4ktier1.ninfer`。engine 加载通过，
每卡峰值 7729 → 7317 MiB（−412 MiB = 1.594 GiB / 4 ✓ 自证）。

**验收（block U，binary `build/`，C8 / 8K / MTP3，三轮交错）。** 确定性部分三轮一字不差：
控制 1423 轮 / drafted 4259 / accepted 2661，候选 1465 / 4386 / 2619。

| | 控制 q6_k | q4_k tier1 | 变化 |
|---|---|---|---|
| tokens/轮 | **2.870** | **2.788** | **−2.86%**（接受率 62.5% → 59.7%）|
| ms/轮（三轮） | 7.0 / 7.7 / 7.0 | 6.8 / 6.8 / 7.5 | 均值 7.23 → 7.03（−2.8%）|
| 轮/s（三轮） | 142.3 / 129.4 / 142.3 | 146.5 / 146.5 / 133.2 | 均值 138.0 → 142.1（**+3.0%**）|
| 聚合 tok/s | 320.6 / 322.2 / 322.0 | 327.0 / 327.1 / 314.3 | 均值 321.6 → 322.8（**+0.4%**，第三轮 −2.4%）|
| prefill | 937.6 / 935.8 / 934.0 | 968.9 / 968.2 / 967.5 | **+3.5%**（三轮 ±0.2%，是真收益）|
| TTFT（最差批） | 1.834 / 1.836 / 1.844 | 1.774 / 1.775 / 1.777 | −3.4% |

**质量闸（`ninfer-perplexity --quick`，`ninfer-ppl-1m-v1`，261,167 tokens）**：
ppl **4.2214 → 4.2490 = +0.656%**（mean NLL 1.440157 → 1.446692，+0.454%），四个 domain 全退
（`ninfer_code` +0.35%、`english_reference` +0.84%）。这是 A8 先例 +0.072% 的 **9 倍**。

**被证伪的假设**：每轮少搬 8.5% 字节只换来 **+3.0% 轮/s**（真贴带宽墙应该 +9.3%），而**同样**少搬
8.5% 字节的 prefill 也只有 +3.5%。所以 C8 那一轮**不是**纯权重带宽 —— 字节 → 轮/s 的实测换算系数
≈ **1/3**，其余 2/3 是每轮固定成本（变更 6 那条 eager 记账之外的 launch 链 + 交换 + host，
见 [[decode-round-cost-artifact-gap]]）。"129.4 轮/s = 374 GB/s = 墙"这个巧合不能再当换算依据用。

**结论**：tier 1 **不晋级** —— decode KPI 打平（+0.4%，在 ±8% 的轮间散布里），却要付接受率 −2.8 个
点 + ppl +0.66%。工件与 `tools/convert/requant_blocks.py` 留着：它是 prefill/TTFT 的 +3.5%/−3.4%
（长上下文 KPI 下才值得重新定价），也是 tier 2/3 的现成写路径。按 1/3 系数折算，tier 2
（`q5_k → q4_k`，−1.03 GiB）≈ **+1.2% 轮/s**、tier 3（`q8_0 → q6_k`）≈ **+1.0%**，都换不过同档的
质量代价 → **量化这条线到此为止**。decode 还剩两条：每轮固定成本（launch 链 / 交换 / host，
现在有了正确系数），或 drafter 接受率（2.87 → 3.3 = +15%，且不花质量）。
NIAH / GPQA 未跑：ppl 已 +0.66% 且 decode 打平，晋级资格先失；若要为 prefill KPI 保留这个工件，
再补 NIAH + GPQA。

**变更 18 — 杠杆 ②（每轮多收 token）第一次实测：ngram copy proposals 在生产形态流量上是净负，关着是对的（2026-11-29）**

**背景：这条杠杆从未被测过。** `--ngram-draft-tokens` 的引擎默认是"只要选了 drafter 就 15"，
但生产启动行写死 `0`，而 P0 夜里**每一个** spec 点都继承了那个 `0`（`run_night.py` 的 MTP3 常量里
就带着它）—— 于是"参数层面无油水"的结论从来没覆盖它。copy proposals 的机制代价不是质量
（copy 出来的 token 由目标模型验过，greedy 输出不变），而是**每轮 verify 宽度**：C>1 时一轮每流最多
16 列（GDN conv-record 工作集），`ngram 15` 把 8×4=32 列变成 8×16=128 列。

**机制先单独标定（block W，fixture 由 `tools/bench/make_copy_fixture.py` 生成）。**
新 fixture `examples/cli/messages/copy_edit_8k.json` 是刻意的上界：9K token 的 agent 轮次里逐字嵌着
一个真文件，指令要求"整文件重打、只改最后那行"，于是 512 token 的测量窗口全是 ≥12-token 的连续 copy。

| | ms/轮 | tokens/轮 | 512 token 解码耗时 |
|---|---|---|---|
| copy 题集 C8：ngram0 → ngram15 | 64.9 → 103.1（**+59%**）| 3.23 → **14.19**（4.4×）| 10.29 s → **3.71 s（2.77×）**|
| copy 题集 C1：ngram0 → ngram15 | 29.9 → 46.0（+54%）| 3.23 → 14.19 | 4.73 s → **1.66 s（2.85×）**|
| AIME（无 copy 机会）C8：ngram0 → ngram15 | 70.5 → 85.5（**+21%**）| 2.90 → 3.08 | 12.42 s → 14.26 s（**−13%**）|

两轮重复到 1% 以内。**宽度不是贵的地方**（4× 列只多 21-59% 的轮时间，和 [[t10-decode-c8-bandwidth-saturation]]
"一轮 2/3 是不随字节缩的固定成本"吻合）；贵的是"这一轮到底有没有 copy 可收"。

**生产形态裁决（`bench/agentic_ab`，130 请求 × 两臂，同一 binary、同一启动行，只差 ngram）。**
`AB_TREATMENT_EXTRA_FLAGS="--ngram-draft-tokens 15"`；控制臂就是生产原样。99.1 min 跑完两臂。

| 指标 | 控制 ngram0 | ngram15 | 变化 |
|---|---|---|---|
| 输出 tok/s（1 流解码）| **70 (66-73)** | 65 (60-71) | **−6.7%** |
| 输出 tok/s（2 流解码）| 90 (86-95) | 85 (80-89) | −6.5% |
| 解码 rounds/s（1 流）| 25.1 | 23.6 | −6.2% |
| tokens/轮（1 流）| 2.77 (2.61-2.94) | 2.75 (2.53-3.03) | −0.5%（区间重叠）|
| 平均 TTFT | 10.8 s | 14.5 s | **+33.6%** |
| p90 TTFT | 15.3 s | 42.5 s | **+178%** |
| 缓存供出的 prompt token | 86.9% | 83.5% | −3.4 点 |
| 实际 prefill 的 token | 801,518 | 1,035,670 | **+29.2%** |
| KV 容量（引擎自报）| 701,952 token | **546,112 token** | **−22%** |
| 整个 workloads 墙钟 | 42.2 min | 55.4 min | +31.3% |

copy 确实发生了，但**太小**：ngram 验过 **12,822 token = 输出的 7.24%**，只落在 **1,538 / 66,819 = 2.3%
的轮**里（那些轮内 8.3 token/轮）。而代价是三重的：(1) 16 列宽度把解码轮拖慢 6%（1-2 流口径；C8 的
AIME 对照是 −13%）；(2) **copy 挤掉神经草稿**——同一轮里 copy 赢的位置不再计 neural accepted，
神经接受率 54.8% → 50.4%，于是 tokens/轮 没涨（2.77 → 2.75）；(3) **copy 索引吃显存**：启动时 KV 容量
直接少 22%（156K token），缓存放下得更少 → 主会话整段重 prefill 从 1 次变 4 次 → prefill 多 29%、
p90 TTFT 翻近三倍。第 (3) 条是 decode 之外偷偷加的，只有回放型负载才看得见。

**结论**：**不启用**，生产维持 `--ngram-draft-tokens 0`（这次是测出来的，不是继承来的）。窄宽度不救：
产量与代价都近似随宽度线性，2.3% 的 copy 轮占比这个比值不变。杠杆 ② 剩下的只有"神经草稿本身更深/更准"
（MTP 头的接受率衰减是主墙；DFlash2 在 row-split 工件上 +68% 单流，但等行宽时它自己多花 53% 轮时间，
且对生产 GGUF 工件惰性）。**新增的度量口径**：以后任何 drafter 改动都要同时报 (a) tokens/轮、
(b) ngram/neural accepted 的**分解**（只看总和会被互相挤掉骗）、(c) 引擎自报的 KV 容量行 ——
`profiles/bench/t10-plan-20261127/arm_stats.py` 一次算齐。
`bench/agentic_ab/runner.py` 为这次适配修了三处（`exec` 前缀让 parse_bat 把 binary 当模型；
就绪探针和回放客户端都不带 `--api-key` 的 bearer，于是一边 600 s 超时、一边 262 个 401），
`tools/bench/flatten_launch_script.py` 负责把生产 bash 启动行摊平成 runner 认的一行格式。

## 13. 2026-11-29：**杠杆 ③（P1-0'，每轮固定成本）先算账** — 计划的第十九处变更

**变更 19 — host 提交在 C8 一文不值（eager 贵 25 倍而轮长不变）；可回收的是 GPU 侧交换地板，重定价为轮的 12.7%（2026-11-29）**

`--no-cuda-graph` 是这条线上最便宜的判决性实验（`profiles/bench/t10-plan-20261127/matrix-g`、
`matrix2-g`，各两轮交替，生产工件 + MTP3 + C8）：

| 点 | 聚合 tok/s | ms/轮 | 引擎自报 `decode_host` µs/轮 |
|---|---:|---:|---:|
| C8 开图（生产行为） | 321.0 / 322.6 | 7.0 / 7.0 | 1,247 / 1,251 |
| C8 `--no-cuda-graph` | 325.3 / 325.0 | 7.0 / 7.0 | **31,307 / 31,384** |
| C1 开图 | 92.5 / 93.0 | 21.7 | 3,161 / 3,108 |
| C1 `--no-cuda-graph` | 91.0 / 89.8 | 27.2 | 26,010 / 26,346 |

host 每轮工作量涨 **25 倍**（1.25 → 31.3 ms/轮），C8 的轮长纹丝不动（eager 反而快 0.7-1.1%，在对照抖动内）。
8 条泳道的队列深度把提交完全藏在 GPU 后面；只有 C1 提交才上关键路径（eager host 26 ms/轮压在 21.7 ms 的 GPU
轮之上，聚合 −3%）。于是两条老推理链一起作废："row-split 输在启动链更长"、"每轮有约 3 ms 的 host 成本可拿"：
引擎自报 `decode.host_exposed_seconds` 的 1.25 ms/轮（全部落在 `program_submit` 类）在 C8 是**潜伏**而不是
暴露，逐点读法见 `profiles/bench/t10-plan-20261127/host_per_round.py`。**任何只减少 host 提交的改动**（加大
CUDA Graph 覆盖、减少 launch 数、把活搬出提交路径）在生产并发下价值约等于零。

顺手补齐 C8 decode 的 GPU 侧预算（新 profile `profiles/bench/t10-plan-20261127/nsys/decode-c8-graphs.nsys-rep`，
decode 切片，device 0，kernel 时间占比；nsys 会把轮时长按 193 ms/轮 vs 7 ms 放大约 28 倍，所以只读占比不读绝对值）：

| 家族 | 占 decode kernel 时间 | 说明 |
|---|---:|---|
| gguf bridge 的 vec/jobs（`src/ops/linear/gguf/ggml_bridge_vec.cuh`） | ~32% | `mul_mat_q` 旁边的 dequant/dot 路 |
| `mul_mat_q` | ~29% | 权重读本身 |
| **TP 交换** | **~18%** | `tensor_parallel_peer_flags_kernel` 10.5% + `tensor_parallel_copies_kernel` 6.9% + 交换侧 quantize 0.8% |
| gated delta net | ~8% | chunked 系列 kernel 在 decode 切片里也占一块 |
| 激活 `quantize_vector_kernel` / rmsnorm / 逐元素 | ~3% | |

每个 engine round 约 220 次 launch，而交换**早就批处理了**（每轮约 19 次 flag launch + 约 3 次 copy-set launch，
每次装多个 range），所以"128 次交换 × 18 µs = 3.4 ms"那句机制描述是错的。绝对地板改由独立探针给出：
0.89 ms/card/round，与 profile 的 10.5% × 7.0 ms = 0.74 ms 对齐。

重定价：**0.89 ms 对今天 7.0 ms 的轮是 12.7%，不是 P1-3 里写的"≤3%"** —— 那个 3% 是拿旧的 25-30 ms row-split
轮做分母算出来的。于是融合（push 进 producer epilogue、await 进 consumer 开头）的天花板是聚合 **+13%** 上下，
外加收回抖动；它是 (B) 方向唯一还有量级的代码杠杆，而它的另一半"少提交几次"已经被证明不值钱。DFlash2 依旧
不推荐：等行宽自罚 +53%，而且在生产 GGUF 工件上懒（decode 走 `mul_mat_q`，小 M kernel 根本没被路由到）。

**受影响的既有结论**：
- P1-3（通信）从"天花板 ≤3%、排最后"改写成：同步协议改写（换 barrier、减 payload、换传输）与"加大图覆盖 /
  减 launch"一起**关闭**；唯一候选是 producer/consumer 两端的融合，天花板 +13%，代价是要动 producer 与
  consumer 两侧，而不是只动交换本身。
- P1-4 与一切"每轮固定成本"的措辞：固定成本按 GPU 侧预算表定价。host 侧会计（`host_exposed_seconds`、launch
  计数、`--no-cuda-graph` 的差值）不能当预算使用，它们在 C8 是潜伏量。
- 杠杆 ① 留下的 1/3 字节系数（变更 17）拿到一半机制解释：轮里约 61% 的 kernel 时间在权重路上，其余是交换
  spin、GDN 与逐元素，它们不随字节缩小。
- 新增可复现工具：`--no-cuda-graph` 作为 C8 提交成本的标准实验（block G）；`host_per_round.py` 从点位
  `requests.jsonl` 直接读引擎自报的每轮 host 与 device-wait。

**变更 20 — 杠杆 ③a 落地并测得：decode partials 走 int8 换来聚合 +14.7%（7.7 → 6.9 ms/轮），AIME26 精度不动（21/30 → 22/30），代价是 accept 掉 1.8 个点（2026-11-29）**

新开关 `--tensor-parallel-decode-partials fp32|bf16|int8`：把 decode 轮的 TP 分片按 prefill 早就在用
的那套机制量化后再过交换。C8 上 FP32 的 decode 轮分片是 640 KiB，超过整写阈值，交换退到 scatter-flags
路（启动日志 143-253 µs）；int8 把同样的载荷压到 152 KiB，选中 peer-write whole 路（30 µs）。

两轮交错，C8 / MTP3 / 8K 提示 / 512 decode，并且这次带上了生产环境的 `NINFER_GGUF_MARLIN=0`
（`matrix-p-m0`、`matrix2-p-m0`）：

| 点位 | 聚合 tok/s | ms/轮 | 轮/s | tokens/轮 | accept | 引擎 host ms/轮 |
|---|---:|---:|---:|---:|---:|---:|
| P0 FP32（今天的生产） | 320.5 / 322.2 | 7.7 / 7.7 | 129.4 | 2.87 | 62% | 1.07 |
| P1 int8 partials | 369.0 / 367.0 | 6.9 / 6.9 | 145.0 | 2.82 | 61% | 3.47 |

**+14.7% 聚合、+12% 轮/s、−10.4% ms/轮**，两轮重复到 1% 以内。引擎自报的每轮 host 翻了 3.2 倍
（1.07 → 3.47 ms）却依旧不上关键路径 —— 这是变更 19 的结论在第二个杠杆上的复现。

质量侧走 AIME26（30 题，生产 flag + 生产环境，`eval/run_t10_decode_partials_ab.sh`）：

| 点位 | 准确率 | 每流 decode tok/s | tokens/轮 | accept | TTFT 中位/p90 | 生成 tokens |
|---|---:|---:|---:|---:|---|---:|
| FP32 partials | 0.700 (21/30) | 39.31 | 2.88 | 62.6% | 0.50 / 1.64 s | 261,093 |
| int8 partials | 0.733 (22/30) | 40.34 | 2.82 | 60.8% | 0.49 / 1.61 s | 287,783 |

n=30 上差一题，测不出精度损失；accept 掉 1.8 个点是真实机制（greedy 轨迹因此在个别题上换分支）。
每流只 +2.6% 是因为思考链的上下文比标度夹具长一个量级，同样 0.8 ms 的固定节省摊在几十 ms 的轮里就不
显眼了。int8 那侧墙钟反而差 7.4% 纯粹是它多写了 10% 的 token（287,783 vs 261,093），不是吞吐回退。

**受影响的既有结论**：
- 交换地板 1.53 ms 里被收回的是 copy 那一半（0.60 ms），0.93 ms 的 barrier 原地不动。按 ms/轮 的线性
  外推，剩下可回收的 barrier 对应 6.9 → 6.0 ms，即融合方向的天花板从 +13% 抬到 **+15% 上下**（P1-3 的
  唯一候选仍然是 producer epilogue push + consumer prologue await）。
- 交换的"占比"是轮价的函数，不是常数：AIME 那种长上下文 decode 轮里，同样的 0.8 ms 只换来 +2.6%。
  任何"某段固定成本占 X%"的说法都必须写明分母是哪条流量。
- 绝对轮长有两个版本：harness 环境不带 `NINFER_GGUF_MARLIN=0`（生产带），控制轮 7.0 ms（MARLIN on）
  vs 7.7 ms（off）。复现任何 decode 杠杆都要显式 `NINFER_GGUF_MARLIN=0`。
- ppl 门禁对这个杠杆无效：`ninfer-perplexity` 的打分前向是 prefill 相位，走的是
  `--tensor-parallel-prompt-partials`，两臂会得到一模一样的数字。decode 数值类改动要用 decode 密集的
   suite（AIME / NIAH / GPQA）把关，工具是 `eval_arm_stats.py`（从 `requests.jsonl` 读每流 decode、
  tokens/轮、accept、host 与 device-wait）。
- 状态：已实现、已测，**已上生产启动行**（2026-11-29 02:37）—— 见下。

**晋升复核（2026-11-29 02:37）**：开关已加进 `/public/llm/ninfer-qwen3.8-27b.sh`，回滚文件
`/public/llm/ninfer-qwen3.8-27b.sh.bak-20261129-pre-int8partials` 与新文件只差这一个开关。在跑进程的
argv 里两个 partials 开关都是 int8（配对规则要求一致）；启动日志按预期打印
`int8 partials: peer-write whole to 152 KiB (30.0 us)` —— 买的就是这条路。线上实例上固定 NIAH 三个
深度全部拿到 `ORCHID=493817; COLOR=COBALT`：8K、64K（62 s）、128K（129 s，顺带说明长上下文 prefill
仍在 ~1,015 tok/s）。n=30 的 AIME 证据仍然偏薄，GPQA 没跑；若后续发现代码类任务回归，回滚是删一个
开关加一次重启。线上聚合的官方复核等 `throughput` 事件积累若干完整泳道区间后再读。

**变更 21 — 杠杆 ③b（producer epilogue push + consumer prologue await）定价后关闭：融合能拿掉的只剩启动开销，轮里的交换时间在 int8 partials 之后基本就是 P2P 字节（2026-11-29）**

先把两条独立的证据摆出来，它们都不依赖 nsys 的百分比（变更 19 之后立的规矩：等待不要按 profile 占比定价）：

1. **block O（已记在案的旧实验）**：`--tensor-parallel-transport peer-read` 把两程 `peer_flags`
   换成单程 `whole`，C8 轮长两种形态都是 7.7 ms/轮，聚合 peer-read 还差 2-5%。协议往返数从 2 降到
   1，轮不动。这就是 ③b 的机制等价实验：融合省的是协议与 launch，不是字节。
2. **晋升后配置的重测**（`nsys/decode-prod-int8part`，按引擎自己的 round NVTX 区间切，新工具
   `exchange_share_within_rounds.py`）：decode 区间内交换 kernel 占 busy 的 **9.8%**；每卡片每轮
   **131 个交换点**（64 层 × 2 all-reduce，与 64 层模型对得上），每点 3 次 launch（quantize +
   copies + reduce/flags），合计 394 次 launch/卡片/轮 —— 按真实 6.9 ms 轮折算，**每次交换 1.7 µs**，
   与一次 launch 的量级相同。其中搬字节的 `copies_kernel` 单项占 6.4%（0.44 ms/轮），协议那截
   （flags + reduce 的 launch）约 0.1 ms/轮。

合起来的判据：**字节在关键路径上，协议不在**。同一形状下改协议形态（block O）轮不动；改字节
（FP32 → int8，变更 20）轮掉 0.8 ms、聚合 +14.7%。所以 ③b 的天花板是协议那一截 ≈ **+1.5-2%**，
而不是变更 20 里外推的 +15% —— 那句外推错在把 0.93 ms 的 barrier 当成可回收；它里面只有约 0.1 ms
是 launch/协议，其余是要过的 P2P 字节和不算关键路径的 spin。

**受影响的既有结论**：
- 变更 20 里"融合天花板 +15%"作废，P1-3 的最后一个候选（producer epilogue push + consumer prologue
  await）**关闭**；P1-3 至此整体关闭。
- 交换这条线只剩字节可打，两个候选，都带明确上限：
  - **int4 partials**（载荷再减半）：按 int8 实验的弹性外推 ≈ **+5%**，代价是 decode 数值再降一档，
    且配对规则会逼 prompt partials 一起降（prefill 质量一起吃风险）。
  - **序列并行交换**（reduce-scatter + gather，让每个 rank 只写自己那一段，写字节少 3 倍）：上限
    ≈ **+6-8%**，但它要求消费链能吃序列分片的激活，是比融合更大的手术（改的是每层的依赖结构）。
- `tp-exchange-protocol-floor` 里"探针 18-30 µs/交换"仍是对的，但那是一次**背靠背串行**交换的地板；
  轮里每次交换只花 1.7 µs 的卡片时间。拿探针数乘交换点数会高估一个量级，两处都要写明分母。

**变更 22 — 字节这条也测到尽头了：载荷 320 KiB 以下再减半买不到任何东西，int4 在写成一个格式之前被取消（block Y，2026-11-29）**

先把配对规则放宽，bf16 才成为免费探针：`rounded_bytes()` 本来就按 BF16 与 Int8 里较宽的那个留缓冲，
每个相位各按自己的格式圆整 —— 拦着的只是 `check_tensor_parallel_partials_pair` 那一条策略检查。删掉它
（`tensor_parallel_rounded_calibration` 取两者中载荷较宽的一路去做 band 标定），于是 prompt 侧继续
int8、decode 侧可以单独试 bf16，一个 GPU 位没多花就把字节弹性的中间点测出来了。

同一形状两点交错（C8 / MTP3 / 8K / 512，生产 `NINFER_GGUF_MARLIN=0`，`matrix-y-m0`、`matrix2-y-m0`）：

| 点位 | 每点载荷 | 聚合 tok/s | ms/轮 | tokens/轮 | accept |
|---|---:|---:|---:|---:|---:|
| FP32 decode partials（P0） | 640 KiB | 320.5 / 322.2 | 7.7 / 7.7 | 2.87 | 62% |
| **bf16 decode partials（Y1）** | 320 KiB | **369.6 / 368.0** | 6.4 / 6.4 | 2.91 | 64% |
| int8 decode partials（Y0，生产） | 160 KiB | 368.9 / 367.9 | 6.9 / 6.2 | 2.82 | 61% |

**4 B → 2 B 省 1.3 ms；2 B → 1 B 一分不省**（聚合差 0.3%，在抖动里）。所以 int4 不值一个格式，取消。

必须写清的混杂：两臂不在同一条路上。band 表里 int8 的 whole 门限是 152 KiB（载荷 160 KiB，正好贴上
peer-write whole 快路，30.0 µs），bf16 的 whole 门限只有 56 KiB（载荷 320 KiB，和 FP32 一样落在
scatter 慢路）。也就是说"字节"和"路由"在这里是缠在一起的，谁单独负责说不干净。但结论不依赖这个分解：
**没有任何 320 KiB 以下的载荷配置打得过 320 KiB**，所以这条路无论机制怎么分都已无奖可领。

顺带一条测量学事实：Y0 两轮自报 ms/轮 6.9 与 6.2（±10%），而它自己的聚合两轮只差 0.3%。这台盒子在
这个分辨率上要看聚合，不要看 `round_cadence.py` 的 ms/轮 列（对照点 P0 当时是 7.7/7.7 稳的）。

**受影响的既有结论**：
- 修正变更 21 那句"字节在关键路径上、协议不在"：**过头了**。载荷从 160 KiB 翻到 320 KiB（而且还从快路
  掉回慢路）聚合只差 0.3%，说明 `copies_kernel` 那 6.4% busy 是和计算重叠的，不是关键路径 —— 又一条
  "busy ≠ 关键路径"（block O 立的规矩的第三次生效）。FP32 那 1.3 ms 是**超过约 320 KiB 之后**的字节钱。
- P1-3（通信）至此**整体关闭**：协议形态（block O）、launch/提交（block G）、融合（变更 21）、字节
  （变更 22）四个方向各有墙钟实测，全都到底了。交换上唯一没测过的只剩"每层两个交换点合成一个"，而
  `tp-exchange-protocol-floor` 早就把它判了（合并要拿 45 KiB 换 6.85 µs 的 barrier，净亏）。
- 新落地的能力：**prompt 与 decode 可以按相位用不同 partials 格式**。它本身不是性能杠杆，但它把
  "给 decode 单独换格式"的实验成本降成一条 flag，这次就是靠它 20 分钟测完字节弹性的。

**变更 23 — prefill/TTFT 的主矛盾不是 kernel，是长会话复用深度：同一个 164,901 token 的 prompt，命中 10 个 anchor 时 prefill 2.1 s，只命中 1–2 个时 188 s（`request_done` 真实流量，2026-11-29 04:40）**

decode 四个方向实测到底之后转 prefill。零 GPU 先读线上 `qwen3.8-27b-ninfer.jsonl` 的 `request_done`
事件，里面有 `result.computed_prefill_tokens`（复用之后真正算的 token）和 `timings_seconds.prefill`
—— 这两把尺子直接把"复用深度"换成 GPU 秒，不用猜。

prompt ≥20K 的 471 条请求：prompt 共 33.23M tok，其中真算 4.31M（13.0%），prefill 墙钟 83.6 min。按
`result.prefix_reuse_path` 分组：

| 复用路径 | n | 实算/prompt p50 | prompt p50 | prefill s p50 | TTFT p50 |
|---|---:|---:|---:|---:|---:|
| `private_endpoint` | 347 | 0.8% | 68,376 | 0.8 | 1.2 |
| `private_long_anchor` | 39 | **37.7%** | 80,393 | **17.6** | 17.6 |
| `private_response_replay` | 21 | 2.3% | 44,639 | 1.3 | 1.3 |
| `shared_stable_prefix` | 19 | **56.1%** | 64,548 | **54.0** | 60.1 |
| `root`（真·首次触碰） | 18 | 100% | 39,175 | 34.2 | 42.6 |

同一长度家族（prompt 164,901，出现 11 次）按 anchor 深度切开才可比：

| anchor 数 | n | 实算 token | prefill | TTFT |
|---:|---:|---:|---:|---:|
| 10（=163,840 tok，99.4%） | 3 | 1,061 | 2.1 s | 8.9 s |
| 2（=32,768） | 3 | 132,133 | 188.3 s | 200.3 s |
| 1（=16,384） | 5 | 148,517 | 187.1 s | 205.9 s |

**同一个 prompt 的 prefill 代价差 90 倍**，而 200 s 的 TTFT 根本不是硬件慢，是引擎明明见过这个 prompt
却只复用了开头 16–32K。全局那 83.6 min prefill 里，浪费集中在 `private_long_anchor` 与
`shared_stable_prefix` 两条（合 58 条请求，中位实算 37.7% / 56.1%）。

机制边界要写清（这一段是从线上 `server_start` 事件的 `engine.context_cache` 回显里读的实际值，不是猜的，
也是本条唯一可信的机制根据）：

```
mode = legacy            automatic_long_anchors = False   endpoint_anchors = True
max_long_anchors_per_continuation = 2     branch_anchors = False
progress_anchor_tokens = 16384            long_anchor_min_spacing_tokens = 1024
max_private_continuations = 16  max_shared_prefixes = 8  device_state_slots = 8
```

于是两个观察都对上了：**16,384 的量化就是 `progress_anchor_tokens = 16384`**（长 prefill 每 16,384 token 落
一个进度 anchor，所以深分叉的复用只能是它的整数倍）；**卡住深复用的是 `max_long_anchors_per_continuation
= 2`** —— 一个 165K 的长会话只留两个长 anchor，分叉点一旦落在留下的 anchor 之下，就要从那里重算 130K+。

> **纠正本条初稿**：我先前根据 `hybrid-prefix-cache-spec.md` 推断生产跑 hybrid，并说
> `--auto-long-anchors`/`--long-anchor-spacing`/`--max-long-anchors-per-continuation` 会被 `throw`。
> 那个推断错了：线上实例跑的是 **legacy** 目录缓存（`mode = legacy`，启动自述
> `private 16 | shared 8 | anchors 2`），这三个旋钮不但可用，而且正是本条的杠杆面。hybrid 侧的
> `--cache-tap-ladder`、`--cache-taps-per-request` 在这里反而不相干。教训：模式这种事要去读线上
> `server_start` 的回显，文档里的"the default"指的是 CLI 开关的默认，不等于这个部署的实际值。

**可试的旋钮（都是 flag，零代码）**：`--max-long-anchors-per-continuation` 2 → 8/12（留下长会话每轮末尾的
anchor，深分叉才能复用到最近的一个）；`--branch-anchors`（分叉分支各留 anchor，深改历史就是一条分支）；
`--progress-anchor-tokens` 16384 → 4096（把浪费粒度从 16K 削到 4K，但上面看到的浪费是 130K 量级，估计不是
主因）。代价都一样：每留一个 anchor 就钉住它路径上的 KV 页，挤压 decode 的 KV 余量（这正是 ngram 那次
KV 容量 −22% 换吞吐的同一种交易），所以必须同时看 C8 轮频与 KV 容量。

**为什么值得读**：这不是吞吐的微秒级优化，而是 83.6 min prefill 里能整段砍掉的重复功，以及那批用户
200 s → 9 s 的 TTFT。顺带纠正一个直觉：`engine_timing.queue_wait_seconds` 实测 p50 0.015 s、p90 0.1 s、
p99 8.0 s、max 39.7 s（n=711）——**TTFT 里没有排队什么事**，就是 prefill 本身在算。所以砍掉重复 prefill
就是直接砍 TTFT，不用经过队列这一层。

**未证的部分**（别当结论）：anchor 留不住是 cap=2 的直接后果还是驱逐，得用受控重放才知道。上面 11 条里
99% 与 10% 交替出现（99% 之后又掉回 10%），这偏向"留不住"而不是"逐轮累积"，但 n=11 且没有驻留计数。

**变更 25 — 变更 23 的因果猜错了：那批 190 s 的长 prompt 不是"anchor 留不住"，是评测流量的真实分叉；prefill 侧剩下的墙是长 prompt 吞吐（block Z 补测 128K/256K 的 split 政策，2026-11-29 09:20）**

`request.request` 段一查就翻案：那 12 条 164,901 token 的请求全是 **`message_count=1, tool_count=0, has_tool_history=false`**
—— 根本不是 agent 会话，是**长上下文评测的单条巨型消息**。再看时间线（`timestamp_unix_ms`，串行）：

| 完成时刻 | 命中 | prefill | TTFT | 与上一条完成间隔 |
|---|---:|---:|---:|---:|
| 16:40:38 | 16,384 | 173.2 s | 218.6 s | — |
| 16:44:08 | 0 | 199.6 s | 209.8 s | 209.8 s |
| 16:56:07 | 32,768 | 188.5 s | 201.1 s | 201.2 s |
| 16:56:18 | **163,840** | **2.1 s** | 10.2 s | 10.3 s |
| 17:22:24 | 32,768 | 185.9 s | 197.2 s | 197.3 s |
| 17:22:30 | **163,840** | **2.1 s** | 6.2 s | 6.2 s |

三条铁证，把三条可能的杠杆各判掉一头：
1. `materialization.best_reuse_prompt_tokens` 与 `prefix_cache_hit_tokens` **逐条相等** —— 引擎找到的就是真实
   共享前缀。命中 16,384/32,768/163,840 正好是 haystack 的块边界（needle 插在第 1/2/10 块），分叉点在哪就
   复用多少。**缓存没有失职**，`max_long_anchors_per_continuation = 2` 也不是绑定约束。
2. **请求完全串行**（每条完成后约 200 s 才下一条）——所以 P2-5 的跨请求 prefill 合批在这条流量上无处发力，
   去重/合并也没有对象（那三次 99% 命中是"刚算完的那条被重发"，已经吃掉了）。
3. 于是 148,517 tok ÷ 190 s = **780 tok/s 的 164K 长 prompt prefill 吞吐**就是这条流量的墙，没有缓存便宜可占。

**还剩一个未测变量，而且正好在痛点的长度上**：block Q 只测到 64K/128K（`NINFER_PROMPT_SPLITS=2/4/8` 单调
变差）。attention 的份额随长度二次涨而 GEMM 只线性涨：64K 时 causal attention prompt kernel 占 19%，推到
164K 约 `19×6.6/(19×6.6+81×2.6) ≈ 37%`。所以"split 无用"这个结论的适用范围只到 64K 量级，**128K/256K 没测过**。
block Z 就是把这个零代码变量补到生产的痛点长度（`long_niah_128k` / `long_niah_256k` 夹具，splits
default/2/4，其余与 block Q 同形：BASE + MTP3、decode 64）。

**受影响的既有结论**：
- 变更 23 里"浪费集中在 `private_long_anchor` 与 `shared_stable_prefix`"要降级：那 83.6 min 里长 anchor 那
  部分的"实算 37.7%"是**真内容**要算的，不是重复功。仍然成立的是它的测量学部分（`computed_prefill_tokens`
  + `prefix_reuse_path` + `queue_wait_seconds` 是读生产 TTFT 的三把尺子，零 GPU 就能定方向）和"TTFT 里
  没有排队什么事"。
- `prefill-reuse-depth-dominates-ttft` 记忆条目同步降级：标题里的因果（reuse depth 决定 TTFT）只对
  "重发同一 prompt"那类命中 99% 的请求成立；对分叉型长评测，复用深度等于真实共享前缀，省不下来。

**变更 26 — split 政策补测到 128K/256K：没有翻转，强迫分裂的惩罚反而随长度变大（block Z，2026-11-29 10:10）**

假设是"64K 判定 splits 无用，但 attention 二次增长，到长上下文可能翻盘"。四个环境变量各跑 128K 与 256K
（`matrix-def`、`matrix-z2`、`matrix-z4`、`matrix-z8`；其余与 block Q 同形：BASE + MTP3、decode 64）：

| `NINFER_PROMPT_SPLITS` | 128K prefill tok/s | 128K TTFT | 256K prefill tok/s | 256K TTFT |
|---|---:|---:|---:|---:|
| default | **933.9** | 139.4 s | **721.2** | 360.9 s |
| 2 | 909.5 (−2.6%) | 143.1 s | 683.1 (−5.3%) | 381.0 s |
| 4 | 896.0 (−4.1%) | 145.3 s | 663.8 (−8.0%) | 392.1 s |
| 8 | 887.2 (−5.0%) | 146.7 s | 659.1 (−8.6%) | 394.9 s |

单调、两点一致、无交叉。**方向与预测相反**：分裂的代价不是"固定 merge 开销 vs 固定扫描"，而是随 key 数
增长得比它省下的还快 —— 所以 block Q 在 64K 的结论不但适用范围到 256K 仍然成立，而且是**越长越成立**。
于是 prompt attention 的 split 杠杆在生产的 164K 痛点上正式关闭。

顺手量到一条有用的标尺：default 自己 128K→256K 从 933.9 掉到 721.2（**−22.8%**）。上下文翻倍、token 数
翻倍而 prefill 速率掉 23%，这就是 attention 二次项在 27B 上的实测价格（我按 64K 时 attention 占 19% 推
的 37% 份额与这个跌幅同向）。

**prefill 侧剩下的都不是零代码了**：
- 吞吐账先算一遍，免得再往错方向投：933 tok/s × 2×27B ≈ **50 TFLOP/s** 聚合，对 4 张 T10 约是 FP16 TC
  峰值的 **~19%**。所以 prefill 离算力墙还很远 —— 但也不是权重带宽墙（chunk 4096 时每 token 摊到的权重
  流远小于 1,320 GB/s 聚合能力，粗算下来权重路只需 ~10.6 GB/s）。落在中间，就是 dequant + MMA 的
  **单算子调度**（P2-1）那一档活，而 QPN 已在那条路上回退三轮。
- `--prefill-chunk` 未测过 128K/256K（生产的 4096 是 2026-11-14 定的最终值，当时按短上下文选的）。但既然
  不是权重带宽墙，把 chunk 加倍不太可能换来成倍吞吐 —— 值得一测收尾，预期是小个位数百分比。
- **真正还没试过的结构性一条：P2-5 跨请求 prefill 合批**。它要解释的反常现象是"64K 下 C2/C4/C8 聚合
  prefill 恒定 ~1,005"——即两个并发 prefill 换不出 2× 吞吐，prefill 在 GPU 上是独占的。这条是新功能面
  （prefill chunk 与 decode lanes 同批），不是 flag。

**变更 27 — P2-5 的前提在 128K 上复现了：prefill 是独占的，两条并发只换 1× 吞吐，而单条只用 ~19% 算力（block AA，2026-11-29 10:40）**

P2-5（跨请求 prefill 合批）挂在天花板普查的一个数上："64K 下 C2/C4/C8 聚合 prefill 恒定 ~1,005"。那个数
是在 8K/64K 配普查自己的 flag 读到的，所以按生产的痛点长度（128K）重测一遍才敢投新功能面。

先修两处夹具陷阱，否则测出来的不是这件事：`concurrency` suite **忽略 fixture**（它固定发 AIME 长解码夹具，
第一轮 0.71 s 就跑完就是这个原因）；而 `context` suite 认夹具、并按 concurrency 起线程池，但它给 N 条
**完全相同**的 prompt —— 引擎若串行，后一条会复用前一条的块（生产上重发 164,901 的 prompt 命中 99%、
2.1 s 就算完），"聚合 prefill"会被复用灌成 2×。于是给 bench_v2 加了 per-lane 会话前缀（仅当
concurrency > 1，单流点与历史逐字节可比），前缀在第一段就分叉，每条都得自己算一遍。

`matrix-aa2-c128`（C1/C2/C4 × 128K、decode 32、其余生产同形）：

| 点 | 并发 | 每条真算 | 聚合 prefill | TTFT 均值 | wall |
|---|---:|---:|---:|---:|---:|
| AA0 | 1 | 130,048 | 931 tok/s | 139.5 s | 139.7 s |
| AA1 | 2 | 130,060 | **922 tok/s = 1.0×** | 217.2 s | 282.1 s |
| AA2 | 4 | 130,060 | **873 tok/s = 0.94×** | 405.1 s | 595.9 s |

三条的 `computed_prefill_tokens` 都等于 `prompt_tokens`（marker 生效，无复用），所以聚合数是真的：
**两条并发 prefill 恰好换 1×，四条比完美串行还差 6%**。TTFT 阶梯 139.5 / 217.2 / 405.1 正好落在
140 / (140+280)/2 / (140+280+420+560)/4 附近 —— 这是**严格串行**的形状，不是"并发但互相抢带宽"的形状。

**结论的关键一分**：这不是 GPU 满了。单条 128K prefill 是 933 tok/s ≈ 50 TFLOP/s 聚合 ≈ 4×T10 FP16 TC
峰值的 ~19%（见变更 26 的账）。**墙是"整个 TP 组一次只跑一个 prefill"的结构**，不是算力也不是权重带宽。
所以 P2-5 的上限很实在：C2 合批若把两条 prefill 塞进同一个前向，聚合 prefill 有望 922 → ~1,800（长
prompt 流量的 TTFT 直接砍半），C4 更有 2× 以上余地，余量就是那 80% 的闲置算力。

**命名要纠正一处**：`--concurrent-prefill`（生产在跑）做的是 prefill 与 decode lanes 重叠，**不是**
prefill 与 prefill 重叠。文档里别再把它当"并发 prefill 已开启"。

**机制读到了确切那一层**（`src/runtime/engine/scheduler.h:235-252`，家族无关的调度器）：
- `concurrent_prefill_` 只门控**准入**：`should_attempt_admission(...)` 里
  `(concurrent_prefill_ || prefill_lanes_ == 0 || staged_prefills_share)` —— 开着它，别的请求能在有
  prefill 在飞时被 admit，但它不管两个 prefill 能不能进同一个前向。
- 注释把执行形状写死了："**prefill units are interleaved one chunk per worker boundary**" —— 不同请求的
  prefill chunk 是**一个接一个**轮流，不是同批。
- **但共享 pass 的机制已经存在**：`staged_prefills_share` 的定义是"每个 staged prefill 只剩最后一块，
  那块能和别人的末块共用一次 pass"。所以短尾请求已经在合批了，只是满尺寸 chunk 不行。这正好解释 AA 的
  C4 比完美串行还差 6%：准入与末块共享带来的额外交接开销。

于是 P2-5 的工作面比我原来假设的小而具体：**不是发明 mixed batch，而是把已经存在的共享 pass 路径从
"只剩末块"放宽到允许两个满 chunk**。已知的两处风险：两路 chunk 的激活内存（chunk 4096 × hidden 5120
已占大头，要么各自减半 chunk，要么加内存），以及一个前向里两段不同 key 长度的 attention（与 decode
lanes 合批时同一类问题，`causal_attention_*` 已有分形状处理）。

**下一步（要写代码，不是 flag）**：mixed batch —— prefill chunk 与另一条请求的 prefill chunk 同批。
先做最便宜的可行性探针：同一前向内两个不同 prompt 的 chunk 在计划层能不能共存（`--concurrent-prefill`
与 `--decode-rounds-per-prefill` 已在调度层管 prefill 窗口，入口应在 `qwen3_5` 的 planning/startup 与
`ops/speculative_round.h` 的批形状处）。风险：27B 的激活内存（chunk 4096 × hidden 5120 已占大头，两路
chunk 要么减半 chunk 要么加内存）、以及 TP 组内两路的 batch 形状不同会让 kernel 退路。

**变更 28 — 共享 prefill pass 从未运行过（引擎自己数出来的）：P2-5 的活是"让它可达"，不是"放宽容量"（block AB/AC + 四次手工探针，2026-11-29 13:20）**

引擎里有计数器 `cumulative_stats_.shared_prefill_passes`，并在 **`/v1/load`** 上给出（`load_report.cpp:75`、
`http_server.cpp:665`）。用它就能分辨"没走这条路"与"走了但没省"——前者是 sizing，后者直接关掉这条线。

先把夹具陷阱修干净（两处都会静默改变结论）：
- **bench 的 `context` suite 以前给 N 条 lane 发同一份 prompt**，串行会退化成"第二条复用第一条"，测不出独占。
  已给 `bench_v2.py` 加 per-lane 会话前缀（仅当 concurrency > 1，单流点仍与历史逐字节可比）。
- **`concurrency` suite 忽略 fixture**（固定发 AIME 长解码夹具）。第一轮 AB 因此 0.71 s 就跑完，什么都没测到。

block AB（两条 ~1.5K prompt，C2）：每条耗时 [2.660, 1.353]、wall 2.661 = **2.00×**；AB3（MTP3 同形）
[2.763, 1.421] 同样 2.0×。block AC（加 `--no-prefix-reuse`）[2.661, 1.354] —— 与 AB1 逐位相同，**否证了
"prompt 末端的 cache capture 挡住了入批"**。更硬的一条来自 AB1 自己的 stats 行：两条 lane 都在 prefill
（`running 2 (prefill 2)`）时 **批因子始终是 `batch 1.00`**。

手工探针（`/v1/load` 计数器）把这件事钉死：
| 探针 | 协议 | spec | 每 lane 耗时 | `shared_prefill_passes` |
|---|---|---|---|---:|
| v3 | chat | none | [1.343, 2.647] | **0**（`computed_prefill_tokens 3,186` 证明确实算了两遍） |
| v4 | `/v1/completions` 原始 prompt（无 chat 模板、无 rewrite frontier） | none | [1.791, 2.711] | **0** |

于是三条可能原因各被否掉一条、收窄到最后一条：capture 不是（AC）、chat 模板 rewrite frontier 不是（v4）、
drafter/MTP 条件不是（AB3 与 AB1 同形）。剩下的是 `prefill_batch_unit()` 顶层守卫
（`prefill.cpp:1805`：`stage_runtime || prefill_hidden.data == nullptr || !round_host`）里的 **`stage_runtime`**。
理由：`prefill_hidden` 在 `startup.cpp:388` 是无条件分配的；`stage_runtime` 只在
`parameters.text.split_execution()` 时创建（`program_impl.cpp:500-502`），而 `split_execution()` 就是
`rank_count > 1`，`text.rank_count = w.text.stages.stages()`（`parameters.cpp:740`），多设备装载时
`default_stage_layers`（`load.cpp:296-377`）按每卡可用显存把层装箱成**一个设备一个 stage**。这台盒子永远
跑 4 张卡，所以 stage_runtime 应当存在，守卫必然命中。**这一条是当日唯一未直接证实的环节**：`/stats`、
`/v1/load` 与 `server_start` 回显都不暴露 stage 数，要证实得加一行启动自述或一次性打印。

**所以 P2-5 的准确定义变了**：不是把 `prefill_batch_capacity()`（现在等于一个 chunk 的总 token）调大，而是
**让共享 pass 在 split-execution（多设备 stage）路线下可用**。好消息是共享 pass 的执行体本身是现成的
（`engine_core.h:2578 run_prefill_batch` → `program->prefill_batch(...)`，之后每 lane 再 `advance_prefill`
记账）；要做的是让程序侧在 stage 路线下也能 Offer 一个 batch unit。要处理的东西：stage 之间怎么把两段不同
prompt 的 chunk 一起往前推（stage runtime 是按层流水的，两段不同长度的列要一起过每一层）、两段的 attention
形状、以及 `prefill_batch_capacity` 从"一 chunk"放宽到"N chunk"时的激活内存（`startup.cpp:388` 的
`prefill_hidden` 是 hidden × effective_prefill_chunk，容量翻倍这块也翻倍）。

**探针学的三条操作教训**（都已进 `manual-server-probe-recipe` 记忆）：`sh 文件.sh --flag x` 会把 flag 丢掉
（文件里没有 `"$@"`）；第一次真实请求要付 CUDA graph 捕获与路由自测（4.5 分钟），任何手工探针必须先
warmup；`nvidia-smi --query-compute-apps` 空不代表显存已落下，今天就因此连撞两次 `startup failed`
（要再等 memory.used 落下）。

**变更 29 — 证实：生产实例上 `prefill batch | shared pass off`，不成立的那一项是 `stage_runtime`（新增启动自述，2026-11-29 13:30）**

`/stats`、`/v1/load`、`server_start` 回显都不暴露 stage 数，所以补了一行启动自述（不是临时打印，留着当
永久诊断）：`GenerationService::batches_prefill()` → `Engine::runs_branches()` → 对 qwen3_5 就是
`Program::runs_branched_reads()`，而它返回的正是 `prefill_batch_unit()` 顶层守卫那三项
（`program.cpp:477-480`）。落点：`src/serve/generation_service.h`（访问器）、
`src/serve/operational_log.cpp`（`engine_capacity()` 里那条 `prefill batch | shared pass on|off`，注释里带
block AA 的数）。改动只读不改行为，编译 149 s。

线上实例（重启后 13:30:31）读出：

```
prefill batch | shared pass off
```

**再把"是哪一项"钉死**（三项守卫只剩一项能假）：
- `round_host`：`program_impl.cpp:310` 只在 `plan.causal_scoring` 为真时才是 `nullopt`，而
  `causal_scoring = options.purpose == EnginePurpose::CausalScoring`（`planning/startup.cpp:1985`）。生产是
  Generation 实例 → **有值** ✓
- `prefill_hidden`：`planning/startup.cpp:388` 无条件 `add_tensor(...)`（尺寸 hidden × effective_prefill_chunk，
  生产 chunk 4096）→ **非空** ✓
- 于是不成立的只能是 **`stage_runtime`**：多设备装载时 `default_stage_layers`（`load.cpp:296-377`）按每卡
  可用显存把层装箱成**一设备一 stage**，`text.rank_count = w.text.stages.stages()`（`parameters.cpp:740`），
  `split_execution() = rank_count > 1`（`execution/parameters.h:116`）→ `program_impl.cpp:500-502` 创建
  `stage_runtime`。这台盒子 20 GB 模型放 4 张 16 GB 卡，必然走这条路。

**P2-5 因此定形**：共享 pass 的执行体是现成的（`engine_core.h:2578 run_prefill_batch` →
`program->prefill_batch(...)`，再逐 lane `advance_prefill` 记账），缺的是**让 split-execution 路线也能 offer
一个 batch unit**。要处理的三件事：(1) 两段不同长度、不同 prompt 的列要一起过 stage 流水的每一层；(2)
`prefill_batch_capacity()` 现在等于一个 chunk 的总 token（`program.cpp:471`），放宽时
`prefill_hidden` 那块 hidden × chunk 的缓冲按比例跟着涨；(3) attention 一次前向里两段不同 key 长度。
风险最高的就是 (1)——它决定这件事是"给守卫放行"还是"重做 stage 流水的批形状"。

**顺带一条给未来会话的捷径**：想知道这台盒子有没有共享 prefill pass，grep 启动日志里的
`prefill batch |`，不用读代码也不用跑探针。

**变更 31 — "共享 prefill pass"为什么从来不跑：拒绝链逐级实测（2026-11-29 18:0x–18:3x）**

`shared_prefill_passes: 0` 之前只有"大概因为 stage"的猜测。这轮把守卫链改成**每个拒绝分支带原因名**
（`prefill_batch_unit()` 里 `refuse("...")`，`NINFER_PREFILL_BATCH_WHY=1` 打印一次），并在 batch 的 card 上补
`card.set_stage_runtime(stage_runtime.get())`——这是其余每个执行点都有的那一行；没有它 `run_layers` 在分片
模型上直接 `throw "a split model needs its stage runtime"`（`execution/text.cpp:2868`），这正是当年守卫拒绝
的理由本身。逐级结果：

1. **生产配置 + 放行 stage**：唯一打印是
   `captures_pending (1 left; next frontier 1627 of 1628, rewrite=0 shared=0 long_anchor=1)`。
   即每个新 prompt 都在**倒数第一个 token** 处排了一个 `long_anchor` capture。
2. **再加 `--no-endpoint-anchors`**：同一条、同样的 frontier。**不是 endpoint anchor 排的。**
3. **再加 `--max-long-anchors-per-continuation 0`**：还是同一条。**也不是 long-anchor 旋钮排的。**
4. **`--max-private-continuations 0`：服务起不来** —— `context cache max_private_continuations must cover
   every active request`。私有续写目录不能小于 `--max-concurrency`。⇒ **这个 prompt 末端 capture 在 legacy
   cache 下是结构性的，没有旋钮能关掉。**
5. **`--no-prefix-reuse`（capture 没了、unit 被报价、一条拒绝都不打印）**：`shared_prefill_passes` 仍然 0，
   但两 lane 的并发形态变了：各自 `prompt_ms` ~1370（不再是一个 2770 一个 1330），合计 2745 ≈ 串行合计 2691。
   说明**折叠还差第二个条件：取某个 lane 那一步时，另一 lane 尚未 staged**（`prefill_lane_mask` 里只有一个
   lane），所以 `batch_size` 永远是 1。

顺带否证两件当时以为相关的事：MTP（`drafter_frontier`）与 chat 模板 rewrite 前沿都排在 `captures_pending`
**之后**，本轮从未成为第一拒绝；`prefilling` 峰值实测到过 2（`/v1/load` 轮询 55 个样本），**准入不是瓶颈**。

**P2-5 因此是两件事，不是一件事**：
(a) **让批处理的 prefill step 能发布各 lane 的 capture**（或让被批的 lane 不排 capture）——这是 `--no-prefix-reuse`
那条臂暴露的门槛，而且代价明确：那个 capture 就是生产 87.3% 前缀命中率的来源，不能简单砍掉；
(b) **把重叠窗口变成真的**：折叠要求"某 lane 只剩末段 ≤ chunk" 且"另一 lane 已经 staged 且剩余 ≤ chunk"
同时成立。1.6K 单段 prompt 下第二个条件永远来不及；128K 下只有 A 的最后 ~4K 那一瞬可能撞见 B。要放宽，
要么在 A 的末段之前就把 B admit/stage，要么允许 unit 跨多个 chunk（`prefill_batch_capacity()` 现在正好等于
一个 chunk，`prefill.cpp` 的 `remaining > prefill_chunk` 也因此必然拒绝长 prompt 的中间段）。

**开关与判据留在代码里**（默认全关，行为与推广版一致）：`NINFER_PREFILL_BATCH_STAGED=1` 放行 stage 路线，
`NINFER_PREFILL_BATCH_WHY=1` 打印首个拒绝原因。启动自述改名为 `prefill batch | one-pass route on|off`，
注释写明它只是路线测试，报价由 `prefill_batch_unit` 决定。

**变更 32 — 折叠第一次真跑通，而且输出逐字相同；主门槛改判为 unit 容量（2026-11-29 18:4x–19:0x）**

真正的边界在执行层，不在守卫：`TextContext::prefill_final_batch` 开头就写着
（`execution/text.cpp:3279`）

```cpp
if (prefill_hidden_.data == nullptr || mtp_enabled() || parameters_.text.split_execution()) {
    throw std::logic_error("batched prefill runs without drafter work or stages and needs prefill hidden");
}
```

先按变更 31 把 capture/MTP 都排除掉（`--no-prefix-reuse` + `--spec none` + 放行 stage），错开起跑让 B 落在
A 的第二段里：折叠**真的发生了**，同时这条断言当场把请求打成 500，于是把 `split_execution()` 那一项挂到同一
个探针开关后面（`NINFER_PREFILL_BATCH_STAGED`，默认关），再测。

**结果：分片模型上的共享 prefill pass 能跑，且正确。**

- 计数器：三轮全部 `shared_prefill_passes: 1`、`shared_prefill_requests: 2`（A 8312 tok / B 1676 tok，
  `--prefill-chunk 4096`，B 在 A 的 3.6 / 4.4 / 5.2 s 起跑三种错开都命中）。
- 正确性：同 seed 同 prompt，off 臂与 on 臂各三轮，输出 sha **六次全等**（`1b6453892473`，答案 `4`）。
  折叠没有把两段的列搅混。
- 收益（只有 wall 可比：折叠时两 lane 的 `prompt_ms` 都计入整趟 pass）：

  | 指标 | fold off | fold on | 变化 |
  |---|---|---|---|
  | 一对请求 elapsed | 8.23 / 8.18 / 8.17 s | 8.03 / 7.99 / 7.99 s | **+2.5%** |
  | 晚到者 B wall（≈TTFT） | 3.83 / 4.57 / 2.97 s | 3.63 / 4.39 / 2.78 s | **+5%** |
  | 已在跑的 A wall | 7.16 s | 8.03 s | **−12%**（A 在等合并 pass） |

**为什么离 block AA 的 2× 还远**：这次只有 A 的**最后一段**与 B 的一段折在一起（4 个 chunk 里折了 1 个）。
折叠的结构是**帮晚到的那条 lane，让已在跑的那条稍等**——晚到者省一整趟，已在跑的那条要多付一点合并列。
所以 2× 需要**大多数 chunk 都能成对**，也就是 `prefill_batch_capacity()` 从"一个 chunk 的总 token"放宽成
"N 个 chunk"（`program.cpp:471`），连带 `prefill.cpp` 的 `remaining > prefill_chunk` 守卫与
`prefill_hidden`（hidden × chunk）的尺寸。

**P2-5 门槛重排**（变更前先后的更正）：
1. **主门槛：unit 容量 = 一个 chunk**（本轮实测：只有末段窗口能折，收益 +2.5%/+5% 而非 2×）。
2. 生产配置下仍必须先解决 `captures_pending`（每个新 prompt 末端一个 capture）与 `initial_mtp_extent`
   （MTP 开着时同样拒绝）——本轮把两者都关掉才看到折叠。
3. ~~执行层不支持分片模型~~ **已排除**：`run_layers` 的 TP 路线在 batch 前向里工作正常，`PrefillSegment` 的
   列打包方式与单 lane 一个 chunk 同类。

探针留在代码里，默认全关：`NINFER_PREFILL_BATCH_STAGED=1` 同时放行 `prefill_batch_unit` 的 stage 报价与
`prefill_final_batch` 的分片断言；`NINFER_PREFILL_BATCH_WHY=1` 打印首个拒绝原因。

**变更 33 — unit 容量放宽到 2 chunk 撞上一串"一个 chunk"不变量，最后一串是 TP 链路 slot（2026-11-29 19:1x–19:3x）**

按变更 32 的结论去试 capacity = 2 chunk（`prefill_batch_capacity()`、unit 守卫、`prefill_hidden` 尺寸三处
一起放宽，仍在同一开关后面）。结果是一路撞不变量，每撞一个就改一个，顺序记下免得下次重走：

1. `TextContext::prefill_final_batch` 的列数断言 `columns + ids > prefill_chunk_` ⇒ 放宽（已改）。
2. `ProgramImpl::advance_prefill_batch`：`columns > prefill_chunk` ⇒ `batched prefill exceeds one prefill
   chunk` ⇒ 放宽（已改）。
3. 再往下是 **`a tensor-parallel pass exceeds its links`**（`execution/text.cpp:2423`）：

   ```cpp
   if (control_bytes > runtime.control.front().slot_bytes() ||
       x.bytes() > runtime.forward.front().slot_bytes() || partial_bytes > exchange.slot_bytes()) {
       throw std::runtime_error("a tensor-parallel pass exceeds its links");
   ```

   即 **P2P 链路 forward slot 的字节上限**。单 lane 的 4096 列 chunk 在同一条链路上没事，因为 T ≥ 768 时它会切成
   pieces 流水（`kTensorParallelPieceColumns = 384`）逐片占链路；**batch 前向没有 pieces**，一趟把全部列压进一个
   slot 就超。实测边界落在 1792 列（能过）与 4094 列（500）之间。

**这一步顺便把 P2-5 的上限定住了**：今天能折的列数受链路 slot 限制，而在那个宽度上实测收益是个位数
（变更 32：一对请求 +2.5%、晚到 lane +5%、在跑的 lane −12%）。要达到 block AA 的 ~2×，前置是三件事，
每件都在别的子系统里：

1. **batch 前向支持 pieces**，或者把 prefill 的 P2P forward slot 按 2 chunk 放大（后者是链路显存的事，
   见变更 22 的 partials/slot 定价）；
2. **capture**：legacy cache 每个新 prompt 末端一个 capture，`captures_pending` 会拒（无旋钮可关，变更 31）；
3. **MTP**：`initial_mtp_extent` / `mtp_enabled()` 两处都拒带 drafter 的 lane。

**没做但已经排除的**：容量本身不是免费午餐 —— 8K/8K 在 capacity 2 chunk 下**一条都没折**（tokenize 后 8312
> 8192，两条 lane 都被 `remaining_gt_chunk` 拒），两臂数字完全相同。放宽容量还要求 prompt 长度落在
"(N-1)·chunk < 长度 ≤ N·chunk" 这种带里才有意义。

探针开关仍是同一组，默认全关（线上进程环境里已确认没有任何一个）：`NINFER_PREFILL_BATCH_STAGED=1`
现在放行四处（unit 报价、batch 前向断言、unit 与 pass 的列数上限、`prefill_hidden` 尺寸），
`NINFER_PREFILL_BATCH_WHY=1` 打印首个拒绝原因。

**变更 34 — 链路 slot 的实测数字，以及"放大 slot"这条路被显存算死；顺带纠正：生产的 prefill chunk 实际是 3584（2026-11-29 19:4x）**

把 `a tensor-parallel pass exceeds its links` 的抛出改成带宽度自述（`text.cpp:2423`），一次重启就从 500 里读到：

```
x 5088 列 = 52,101,120 B   forward slot = 36,700,160 B
control 40,720 B            control slot = 114,752 B
partial 104,202,240 B       exchange slot = 7,340,032 B
```

**纠正一个用了几天的数字**：`effective_prefill_chunk = min(plan.prefill_chunk, plan.capacity)`
（`planning/startup.cpp:145`），这台盒子上 `plan.capacity = 3584`，所以 **`--prefill-chunk 4096` 实际跑的是
3584 列一趟**。forward slot 36,700,160 ÷ (5120 × 2 B/列) = **正好 3584 列** —— 链路就是按一个有效 chunk 定的。
连带否掉一个待做实验：`--prefill-chunk 8192/16384` 都会被同一夹子夹回 3584，**chunk 向上扫描在这台盒子上没有意义**
（只有向下有意义）。

**"把链路 slot 放大到两个 chunk"这条路当场算死**：

- forward slot 要 ≥ 7168 列 bf16 ⇒ 73.4 MB（现 36.7 MB，翻倍）。每 rank 对 3 条链路、`round_slots = 4`
  ⇒ 约 +440 MB/rank。
- fp32 partial 要 ≥ 5088 列 × 5120 × 4 B = 104 MB，而 exchange slot 现在 **7.34 MB** —— 要 **14×**，
  按 slot 数与链路数摊下来 ≈ +1.2 GB/rank。
- 这台盒子 KV 之后每卡只剩 1.54 GiB（`capacity` 日志），**买不起**。

⇒ **唯一负担得起的路径是 pieces**：单 lane 的 3584 列 chunk 之所以没事，是因为 T ≥ 768 时 prefill 会切成
pieces 逐片过链路（`kTensorParallelPieceColumns = 384`，`kPieces = 4`），pieces 不吃显存。batch 前向过不去
pieces 的门（`text.cpp:2576-2580` 要 `!positions`，piece 的 `envelope`/`behind` 也只描述**一段**连续列），
所以 P2-5 的实现工作是：**让 pieces 循环接受逐段 positions 与逐段 causal envelope**。这是设计活，不是改断言。

顺带记下探针里看到的折叠实际尺寸：A(10496 tok) 与 B(2784 tok) 折叠出 **5088 列**一趟（3328 的余下部分 2304 + 2784），
说明引擎在 capacity 7168 下确实会凑两 lane 的列，只是过不了链路。

**变更 35 — pieces 设计落文（2026-11-29 20:0x）**

上一步的结论落成可动手的设计：**`docs/maintainer/shared-prefill-pieces-design.md`**。里面写清了 pieces 今天的
六道门（含文件行号）、为什么 batch 过不去（`active_segments_`/`active_sequence_batch_`/显式 `positions`，
以及一件 piece 只有一个 causal envelope）、要改成"每个 (piece, 段) 一个 envelope"的具体式子，以及 GDN 层在
piece 边界上不能重放段状态这条最容易踩的坑。**一个此前怀疑的门槛被 artifact 自己否证**：它 64 层全是
`mlp/gate|up|down` 稠密 MLP、没有任何专家张量，所以 pieces 的 `dense` 门在这个模型上是成立的。
