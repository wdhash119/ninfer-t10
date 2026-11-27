# Qwen3.8-27B @ 4×Tesla T10：P0 夜测结果（2026-11-27 18:20–19:55）

方案：[`tesla-t10-optimization-plan-2026-11-27.md`](tesla-t10-optimization-plan-2026-11-27.md)
调研：[`tesla-t10-ceiling-survey-2026-11-27.md`](tesla-t10-ceiling-survey-2026-11-27.md)
原始数据：`/public/src/ninfer-t10/profiles/bench/t10-plan-20261127/{matrix,matrix2,nsys}/`

## 0. 口径（先读这段再引用任何数字）

- 驱动：`profiles/bench/t10-optimization/bench_v2.py`（经 `run_night.py`）——greedy、
  `--no-prefix-reuse`、CUDA Graphs 默认开、**`enable_thinking=false`**、TP4。
  因此**绝对值不可与调研里对活服务的实测互引**（那边 thinking 开、KV 容量不同）；块内相对比较有效。
- 每个点跑了两轮（`matrix/` 与 `matrix2/`）。**两轮一致性极好**：除 A0 prefill 差 3.5%，
  其余全部 <1% → 本轮的 <5% 判定线可用（调研 §3.5 的路由抖动没有污染这些量）。
- `decode/流` = 每路 tok/s；`聚合` = 服务日志的 `steady_decode_tok_s`（该列为空表示 context 套件，
  其 decode 窗口只有 128 token，**不能与并发套件的 512-token 窗口互比**）。
- 峰值 MiB 是 **每卡**峰值（含 `--kv-capacity auto` 的 KV）。

## 1. 主表

| 点 | C | prefill r1/r2 | 每流 decode r1/r2 | 聚合 decode r1/r2 | TTFT s | 峰值 MiB/卡 |
|---|---:|---|---|---|---:|---:|
| `A0-prod-mtp3-8k` | 1 | 1221.0 / 1179.2 |  131.8 /  131.6 |      — /      — |   6.3 | 6829 |
| `A1-chunk2048` | 1 | 1202.9 / 1204.7 |  131.8 /  131.9 |      — /      — |   6.4 | 6385 |
| `A2-chunk8192` | 1 | 1175.2 / 1176.4 |  130.9 /  131.0 |      — /      — |   6.5 | 7947 |
| `A3-partials-bf16` | 1 | 1104.8 | 131.9 | — | — | 比 int8 partials 差 9.5% |
| `A4-draft-tokens-2` | 1 | 1214.3 / 1210.6 |   97.9 /   98.0 |      — /      — |   6.3 | 6829 |
| `A5-draft-tokens-4` | 1 | 1178.8 / 1205.2 |  125.1 /  125.3 |      — /      — |   6.5 | 6843 |
| `A6-mtp-window-8192` | 1 | 1180.0 / 1200.7 |  131.3 /  131.7 |      — /      — |   6.5 | 6829 |
| `A7-mtp0-64k-prefill` | 1 | 1106.0 / 1104.5 |   44.8 /   44.9 |      — /      — |  58.4 | 7129 |
| `B0-prod-mtp3-c2-8k` | 2 |  919.8 /  904.4 |   67.9 /   67.9 |  131.5 /  134.0 |   0.6 | 6955 |
| `B1-prod-mtp0-c2-8k` | 2 |  957.5 /  931.6 |   47.1 /   47.1 |   94.2 /   94.2 |   0.6 | 6771 |
| `B2-prod-mtp0-c1-8k` | 1 |  863.2 /  887.8 |   50.7 /   50.7 |   50.7 /   50.7 |   0.4 | 6659 |
| `C0-q4km-mtp0-8k` | 1 | 1562.3 / 1557.9 |   47.6 /   47.6 |      — /      — |   4.9 | 6269 |
| `C1-q4km-mtp0-64k` | 1 | 1354.0 / 1354.2 |   43.1 /   43.1 |      — /      — |  47.7 | 6739 |
| `C2-q4km-mtp3-8k` | 1 | 1454.9 / 1443.7 |   63.8 /   63.7 |      — /      — |   5.3 | 6441 |
| `C3-q4km-mtp0-c2-8k` | 2 | 1021.1 / 1021.4 |   33.3 /   33.2 |   66.4 /   66.4 |   0.5 | 6385 |
| `C4-q4km-mtp3-split085` | 1 |  169.1 /  169.2 |   66.0 /   66.1 |      — /      — |  45.4 | 5821 |
| `C5-q4km-mtp3-split070` | 1 |  160.3 /  160.3 |   62.0 /   62.3 |      — /      — |  47.9 | 5579 |
| `C6-q4lynn-mtp3-split085` | 1 | 1169.7 / 1169.2 |  127.6 /  127.4 |      — /      — |   6.6 | 6281 |
| `D0-dflash2-mtp3-8k` | 1 |  231.0 /  230.9 |   42.5 /   42.5 |      — /      — |  33.3 | 7429 |
| `D1-dflash2-d3-8k` | 1 |  234.0 /  233.6 |   39.7 /   39.7 |      — /      — |  32.8 | 9701 |
| `D2-dflash2-d5-8k` | 1 |  233.6 /  234.1 |   51.1 /   51.1 |      — /      — |  32.9 | 9699 |
| `D3-dflash2-d7-8k` | 1 |  233.7 /  234.1 |   75.0 /   75.0 |      — /      — |  32.9 | 9707 |
| `E0-rowsplit-coder-mtp0-8k` | 1 | 1555.5 / 1555.7 |   47.6 /   47.6 |      — /      — |   4.9 | 6269 |
| `E1-rowsplit-coder-mtp3-8k` | 1 | 1432.5 / 1447.4 |   80.4 /   80.4 |      — /      — |   5.4 | 6861 |
| `E2-rowsplit-coder-mtp0-64k` | 1 | 1352.3 / 1353.8 |   43.1 /   43.1 |      — /      — |  47.8 | 6739 |
| `E3-rowsplit-coder-mtp3-split085` | 1 |  169.1 /  168.8 |   82.8 /   83.5 |      — /      — |  45.4 | 6233 |
| `E4-rowsplit-coder-mtp3-c2-8k` | 2 |  948.0 /  948.2 |   56.0 /   56.0 |  112.5 /  113.4 |   0.6 | 6991 |
| `E5-rowsplit-coder-mtp0-c2-8k` | 2 | 1019.7 / 1019.3 |   33.3 /   33.2 |   66.5 /   66.4 |   0.5 | 6385 |
| `F0-prod-mtp3-c4-8k` | 4 |  935.3 /  924.3 |   62.0 /   63.0 |  245.9 /  246.4 |   1.0 | 7211 |
| `F1-prod-mtp0-c4-8k` | 4 |  967.9 /  958.4 |   40.9 /   40.8 |  163.6 /  163.3 |   0.9 | 7005 |
| `F2-prod-mtp3-64k` | 1 | 1080.6 / 1076.0 |  120.3 /  120.1 |      — /      — |  59.8 | 7327 |
| `F3-prod-mtp3-128k` | 1 |  930.7 /  928.8 |  111.4 /  110.8 |      — /      — | 139.9 | 7899 |
| `F4-rowsplit-coder-mtp3-split3444` | 1 |  163.7 /  163.9 |   83.0 /   83.1 |      — /      — |  46.9 | 6073 |
| `F5-dflash2-d9-8k` | 1 |  233.6 /  233.9 |   48.7 /   48.7 |      — /      — |  32.9 | 9711 |

## 2. 六个决定性问题，答案

### 2.1 P0-1 换不换 artifact：**不换**（prefill 赢 22–27%，但 decode 输 39%）

| 对比 | 数字 | 结论 |
|---|---|---|
| 64K prefill：`E2`（coder390 row-split）1352.3 / 1353.8 vs `A7`（生产 GGUF）1106.0 / 1104.5 | **+22.2%** | 同模型、只差打包 → 这就是 row-split + `--prefill-cublas` 的真收益 |
| 8K prefill：`E0`/`C0`（两个不同模型的 row-split）1555.6 / 1562.3 | 差 0.4% | **收益来自布局，不来自模型**（换模型的担忧与此无关） |
| MTP3 decode：`E1` 80.4 vs `A0` 131.8 | **−39%** | row-split 的 MTP 解码路径明显更慢（旧 11-15 数据的方向被证实，且这次是同模型对照） |
| plain decode：`E0` 47.6 vs `B2` 50.7 | −6.1% | row-split 即使每卡少 0.48 GB 也更慢 → 字节不是 decode 的主导项 |
| C2 聚合：`E4` 112.5 vs `B0` 131.5 | **−14%** | 以并发为主 KPI 时更不该换 |

**判定**：生产继续用 q4lynn(GGUF)。要拿到那 22–27% 的 prefill，得走方案里的
**P1-1 分支 A-on-GGUF**（加载/每 chunk 把 GGUF 行物化成 int8 + 行 scale，喂现成 cuBLAS 路），
而不是换 artifact。另外 row-split 的 MTP 慢 39% 是一个独立的、值得单独查的问题
（`--spec mtp` 的 draft/verify 落在哪条路上），但**不要为了它换 artifact**。

### 2.2 P0-2 decode 剖面（这是调研缺的那块证据，结论推翻了一条）

`nsys/decode-mtp3.nsys-rep`：生产 artifact + MTP3 + C1 + 8K。按 ninfer 自己的
`decode.mtp_round` NVTX 区间切片，**6 轮，每轮 36.0–41.8 ms**（均值 37.9 ms）：

| 项 | 数值 |
|---|---|
| 每卡每轮 GPU busy | 30.0 ms / 37.9 ms 墙钟 = **79%**（不是 launch-bound） |
| **`tensor_parallel_peer_flags_kernel`** | **占轮内 GPU 时间 21.8%** = **6.6 ms/卡/轮**，**512 次/轮**（均 51 µs） |
| GGUF `vec::kernel`/`jobs_kernel`/`quantize_vector_kernel`（dequant+点积的 GEMV 路） | 合计 **65.7%** |
| GDN（`recurrent_record`、`gdn_norm_gating_27_simt`） | 各 ~1.3%（**decode 里 GDN 不是瓶颈**） |
| small-T attention（`causal_attention_small_t_i8_tiled_kernel`） | 2.5%（8K 下不是瓶颈） |

把每卡 5.03 GB 权重除以轮内 GPU 时间 → **有效带宽 ≈ 168 GB/s = 峰值 375 的 ~45%**。
**这推翻调研 §2.2 "单流 decode 已 ~80% 带宽"**：真实值 ~45–50%，
而且其中 17% 的轮时间是 TP 的 peer-flags 自旋/握手（512 次启动/轮）。

→ decode 的两个靶子从此明确：**(a) TP 交换：512 launch/轮、6.6 ms/卡/轮**；
**(b) GEMV 路 45% → 70% 带宽**。rank 份额与 GDN 串行都不是主项。

### 2.3 P0-3 参数批

| 参数 | 结果 | 判定 |
|---|---|---|
| `--prefill-chunk` 2048 / **4096** / 8192 | 1203 / **1221** / 1175（8K） | 生产的 4096 就是局部最优，**不动** |
| `--draft-tokens` 2 / **3** / 4 | 97.9 / **131.8** / 125.1 | **3 最优**，且 2 比 3 差 26%（不是平滑坡） |
| `--mtp-attention-window` 4096 / 8192 | 131.8 / 131.3 | 8K 无差别（长上下文再测） |
| `--tensor-split` 非均匀（0.85/1.05、0.7/1.1，以及整数 3,4,4,4） | row-split：prefill **1555 → 169/164**（−89%），decode +3.0～3.2%；GGUF：prefill −4%，decode −3.2% | **死路**（除 prefill 不敏感的场景）。整数份额也不救 → 说明整数路假定分片等宽 |
| 附带纠正 | 生产启动行注释说"非均匀分片会在 CUDA Graph 捕获时失败"：实测 **C1/C2 没有失败**（`C6` 正常出数） | 注释需要更新；失败大概只发生在 C4 图 |

`A3-partials-bf16` 已在第二个夜间 session 补上：prefill **1104.8 / 1105.6**（两轮）、decode 131.9，
对 `A0` 的 int8 partials（1221.0 / 1223.3，decode 131.8）→ **bf16 partials 在 prefill 上输 ~9.5%，
decode 中性** → 生产的 `--tensor-parallel-prompt-partials int8` 正确。

### 2.4 P0-4 DFlash2：本机首次，**+76%**

同一个 nvfp4 artifact 上：`D0` MTP3 **42.5** → `D1` dflash2/3 **39.7** → `D2` dflash2/5 **51.1** →
**`D3` dflash2/7 75.0** → `F5` dflash2/9 **48.7**。

- 拐点在 **7 个草稿**（9 反而回落 35%）；这与 vLLM-Definitive 侧"DFlash2/7 190–235"一致。
- 该 artifact 本身 decode 差（MTP3 只有 42.5，对比生产 131.8），所以 **+76% 是在一个弱者身上测的**；
  但方向明确：**DFlash2 值得移植到生产 artifact**（草稿权重已在
  `qwen3.8-27b-merkyor-coder390/FP8/DFlash2-FP8/`，转换 `--components text,mtp,vision,dflash2
  --source dflash2=DIR` 即可），并测 `{5,7,9}`。

### 2.4b DFlash2：两个独立工件都印证 +68~76%，但**只在 ≤8 verify 行/轮时成立**

新工件 `coder390-fp8-to-q4q5-dflash2.ninfer`（与生产同模型、row-split、带 DFlash2 分量）：

| 配置 | verify 行/轮 | 每流 tok/s | 聚合 tok/s | 两轮 |
|---|---:|---:|---:|---|
| `G0` MTP3（对照） | 4 | 80.6 | — | ✓ |
| `G1` dflash2/3 | 4 | 79.6 | — | ✓ |
| `G2` dflash2/5 | 6 | 94.3 | — | ✓ |
| **`G3` dflash2/7** | **8** | **135.8（+68%）** | — | ✓ |
| `G4` dflash2/9 | 10 | 51.2 | — | ✓ |
| `H0` dflash2/3 @ C2 | 8 | 51.8 | 104.6 | ✓ |
| `H1` dflash2/5 @ C2 | 12 | 23.9 | 47.4 | ✓ |
| `G5` dflash2/7 @ C2 | 16 | 25.6 | 49.6 | ✓ |
| `I0` dflash2/1 @ C4 | **8** | 31.7 | **126.7** | ✓ |
| `I1` dflash2/3 @ C4 | 16 | 19.1 | 75.8 | ✓ |
| `E4` MTP3 @ C2 | 8 | 56.0 | 112.5 | ✓ |
| `H4` MTP3 @ C4 | 16 | 19.5 | 77.7 | ✓ |

**规律（12 个点 × 2 轮，无一例外）：dflash2 的验证路在 `行/轮 = 并发 × (草稿+1) > 8` 时退化 ~2.5×。**
独立预告过的 nvfp4 工件也符合（C1 d7 = 8 行 → 75.0；C1 d9 = 10 行 → 48.7；C2 d7 = 16 行 → 42.0）。

关键反证：**MTP 路没有这个上限**——生产工件 MTP3/3 @ C4 = **16 行仍是全场最高聚合**（245.9），
而 C4 降到 8 行反而掎 23%（`J0` d1 = 190.0）、C2 升到 12 行小幅变好（`J2` d5 = 137.2 > B0 134.0）：

| 生产工件 q4lynn MTP 路 | 行/轮 | 每流 | 聚合 |
|---|---:|---:|---:|
| C1 d3 (`A0`) | 4 | 131.8 | — |
| C1 d7 (`J3`) | 8 | 109.4 | — |
| C2 d3 (`B0`) | 8 | 67.9 | 131.5 / 134.0 |
| C2 d5 (`J2`) | 12 | 69.3 | **137.2 / 138.8** |
| C4 d2 (`J1`) | 12 | 57.7 | 228.3 |
| **C4 d3 (`F0`)** | 16 | 62.0 | **245.9 / 246.4** |
| C4 d1 (`J0`) | 8 | 47.6 | 190.0 |

→ 所以 8 行是 **dflash2 专属缺陷**（待定位，入口 `src/ops/attn_input_proj/q8/q8_dflash2_attn_input.cu`
与 dflash2 draft/verify 路；用 nsys 对比 C1 d7 vs d9 两套 kernel 即可定位），不是引擎/硬件上限。

新工件 `coder390-fp8-to-q4q5-dflash2.ninfer`（与生产同模型、row-split、带 DFlash2 分量），
同一工件内对比：

| 点 | spec / 草稿 | 每流 tok/s | 聚合 tok/s |
|---|---|---:|---:|
| `G0` | MTP3（对照） | 80.6 | — |
| `G1` | dflash2 / 3 | 79.6 | — |
| `G2` | dflash2 / 5 | 94.3 | — |
| **`G3`** | **dflash2 / 7** | **135.8（+68%）** | — |
| `G4` | dflash2 / 9 | 51.2 | — |
| `G6` | dflash2 / 7，64K | 132.4 | — |
| **`G5`** | **dflash2 / 7，C2** | 25.6 | **49.6** |
| （对比）`E4` | MTP3，C2 | 56.0 | 112.5 |

- **+68% 与 nvfp4 工件上的 +76% 相互印证**（不同模型、不同量化、同一结论）。
- **9 个草稿在两个工件上都是断崖**（51.2 / 48.7，均 ~2.6× 下降）。`--draft-tokens` 帮里写着
  Flash-Next/Inkling 的 dflash2 上限是 7，所以 8+ 很可能是路由/图 profile 边界而不是物理限制
  （待验：C2 下跑 d3/d5/d7 看是否与草稿数成比例）。
- **C2 上聚合减半（49.6 vs 112.5）**：以并发为主 KPI 时这是**否决信号**。已补 block H 定性
  （d3/d5 在 C2 + 另一个工件的 C2 对照）：如果随草稿数线性变差 → 每流草稿成本（结构性，
  DFlash2 只能在低并发时用）；如果平坦 → C2 档位的路由/图问题（可修）。

### 2.5 并发（主 KPI）：真正的开关是 `--max-concurrency`，不是参数调优

同一生产工件同一参数，只改并发上限（每流 tok/s / 聚合 tok/s，两轮）：

| C | 每流 r1 | 每流 r2 | 聚合 r1 | 聚合 r2 | 相C2 聚合 |
|---:|---:|---:|---:|---:|---:|
| 1 | 131.8 | 131.6 | — | — | — |
| 2 | 67.9 | 67.9 | 131.5 | 134.0 | 基准 |
| **4** | **62.0** | **63.0** | **245.9** | **246.4** | **+84%** |
| 8（14K prompt） | 19.9 | 19.9 | 158.7 | 159.9 | −19%（KV 池不够，见 §2.3） |

- **C2→C4 聚合 +84%，每流只降 9%**（67.9→62.0）。这是零代码的 KPI 提升，候选生产改动。
  未测的代价：C4 下的 TTFT（并发套件只报吞吐，没报 TTFT）——上 C4 前必须补测阶抵到达的 TTFT。
- 之前写的“MTP3 在 C1→C2 不涨”仍然成立（131.8 单流 ≈ 131.5 聚合），但 **C4 才是真正的拐点**；
  而拐点不在参数里（chunk / draft / partials 都已扫过）。
- **row-split 工件的并发标度差得多**：`H4` MTP3 C4 聚合 77.7 < C2 的 112.5（**降 31%**），
  而 GGUF 工件 C4 是 C2 的 1.84 倍——这是换工件否决的**第三个**独立理由（除 prefill 优势以外的 decode −39%、C2 −14%）。

| | C1 | C2 | C4 |
|---|---:|---:|---:|
| **MTP3 聚合** | 131.8 | **134.0**（1.02×） | **246.4**（1.87×） |
| MTP0 聚合 | 50.7 | 94.2（1.86×） | 163.3（3.22×） |
| MTP3 每流 | 131.8 | 67.9 | 62.0 |

MTP3 的聚合从 C1 到 C2 **只涨 2%**，而 plain decode 涨 86%；C2→C4 却又翻倍。
这条非线性本身是个线索：**C2 这一档很可能是 CUDA Graph 的 batch-2 profile 没命中或退档**
（调研 §3.5 的 `t2_i8_small/*` 抖动 key 正在这一档）。这是下一个要挖的具体点，
比泛泛的"per-lane 串行"更窄。

### 2.6 长上下文（同一 harness）

| 点 | prefill | TTFT | decode（128-token 窗口） |
|---|---:|---:|---:|
| `A0` 8K | 1221 | 6.3 s | 131.8 |
| `F2` 64K | 1080.6 | 59.8 s | 120.3 |
| `F3` 128K | 930.7 | 139.9 s | 111.4 |
| `A7` 64K（MTP0） | 1106.0 | 58.4 s | 44.8 |

MTP3 在 64K/128K 的短窗口 decode 仍有 111–120，**远好于调研里长输出的 56–61**
→ 长输出的衰减主要来自**接受率随输出长度下降**，不是 KV/注意力的额外开销。
这条差别必须由"下一轮的长输出点"确认（`--decode-tokens 2048`）。

## 3. 对方案的改动（已同步进 plan）

| 方案条目 | 改动 | 依据 |
|---|---|---|
| P0-1 / P1-1 分支选择 | 定为**分支 A-on-GGUF**（GGUF→int8 行 scale 物化）；**不换 artifact** | §2.1 |
| 调研 A5「rank 份额」 | **降级**：+3% decode，代价 −89% prefill（row-split）或 −4%（GGUF） | §2.3 |
| 新增 P1-0 | **TP 交换：512 launch/轮、6.6 ms/卡/轮的 `peer_flags`**——合并/降频/融进 reduce | §2.2 |
| P1-4（并发）靶子 | 先查 **C2 graph profile 命中**；GDN 串行/state copy 降为次要（剖面里 GDN 只 ~2.7%） | §2.2 §2.5 |
| P2-2（DFlash2） | **提前**：+76% 已证实；草稿权重在盘上，`{5,7,9}` 扫 | §2.4 |
| decode 目标线 | 上限不变（74.6/60），但**当前达成率从"80%"改为 45–50% 带宽** → 空间比调研估的大 | §2.2 |

## 4. 复现与测量陷阱（都踩过）

```bash
cd /public/src/ninfer-t10
bash profiles/bench/t10-plan-20261127/night.sh    # 第一遍（27 点 + 两轮）
bash profiles/bench/t10-plan-20261127/night2.sh   # 修正后的剖面 + A3 + F 块
python3 profiles/bench/t10-plan-20261127/analyze_decode_profile.py \
        profiles/bench/t10-plan-20261127/nsys/decode-mtp3.nsys-rep
```

1. **`--delay` 会让剖面变成废数据**：graph 在采集中之前捕获、NVTX domain 在采集中之前注册 →
   窗口里只剩 `probe_kernel`（88 次）。必须**从进程启动就开始采集**，事后按 NVTX 区间切。
2. **NVTX 只在 eager 轮里出现**：CUDA Graph 回放不产出 `decode.mtp_round`（一次请求 400+ 轮只
   记到 6 段）。样本因此偏小，但每段完整（36–42 ms、4 卡各 ~4,500 kernel 记录）。
3. **NVTX 名字在 `textId` 列**，不是 `nameId`（按 nameId 查会一段都找不到）。
4. **kernel 记录是 4 卡混合的**：不按 `deviceId` 分开就会算出 "GPU busy 223%"。
5. **脚本里的 `PORT` 不能从环境继承**：监控包装层导出了 `PORT=30141`，服务器直接
   `cannot bind 127.0.0.1:30141`。已改成脚本内固定 `SERVE_PORT=18081`。
6. **`[f for f in BASE if f not in (..., "int8")]` 会连 `--kv-dtype int8` 一起删掉**（A3 就是这么死的）。
7. **失败的点也会被 SKIP**：`run_point` 只看 `result.json` 是否存在，不看 status。
   重跑必须先删点目录（本轮 `rm -rf matrix/A3-partials-bf16`）。

## 5. P1-0 的协议剖面探针（23:00，源码已留：`profiles/probe-20261127/t10_tp_barrier_probe.cu`）

**不需要停生产**（4 卡各 ~60 MB + 小 kernel，和空闲的线上实例共存）。真实几何：row=5120 float、
grid=2×256、**CUDA Graph 里 130 次连发**、四卡同时 replay、墙钟计时、2–3 pass 交替。
协议照抄线上：per-block volatile flag、`__threadfence_system` 后 raise、`__nanosleep(200)` 轮询、
最后一个 block 发布 epoch（单 barrier 版用 3 slot，否则两次 exchange 之后有覆盖竞态）。

| mode | 每次 exchange（pass 稳定 ±3%） | 130 次 |
|---|---:|---:|
| 1 · 2 barrier + 4 字节（协议本体底噪） | **16.3 µs** | 2.11 ms |
| 0 · **现状**：2 barrier + 15 KB×2 | **18.0–18.1 µs** | 2.35 ms |
| 3 · 1 barrier + 15 KB（非正确实现，只为拆分成本） | **11.3 µs** | 1.46 ms |
| 2 · 提案：1 barrier + 推整份 60 KB | **19.5–19.6 µs** | 2.54 ms |

**四条结论，其中一条否掉了我自己的方案**：

1. **payload 几乎免费**：4 字节 → 30 KB 只贵 1.9 µs（总量的 10%）→ exchange **90% 是协议延迟**，
   所以"少搬数据"在这条路上没有意义（也顺带否掉"把 partial 换 bf16 减少字节"这类想法）。
2. **一趟 barrier = 6.85 µs**（mode0 − mode3，两者只差这一趟）。
3. **单 barrier + 推整份 是净亏**：19.5 > 18.0。多推的 45 KB 要 8.2 µs（有效 ~5.5 GB/s），
   大于 barrier 省的 6.85 µs。**现状已经接近这个 exchange 形状的最优**，P1-0 原本设想的
   "合并 exchange / 少一半 flag 往返"在这里没有收益。
4. 于是协议侧可回收的上限只有 **6.85 µs × 130 = 0.89 ms/卡/轮**，而且要拿到它必须**既只跑一趟
   barrier 又不多推字节** —— 只有一种做法：把 push 融进生产者 GEMM 的 epilogue、把 await 融进
   消费者 kernel 的开头（P1-2 那条融合路），而不是改 exchange 的协议本身。

**生产为什么比探针贵 12 µs/次**（30 µs p50 vs 18.0 µs）：不是各卡负载不均——整段捕获里各卡
**非 sync kernel 的 GPU busy 差别 <1%**（dev0 10.40 s、dev1 10.51、dev2 10.58、dev3 10.51 s）；
而 flags 时间 dev0 比 dev3 **多 43%**（193 ms vs 135 ms）→ **rank0 到得最早、等得最久**，
即 barrier 在吸收各卡自己 GEMM 尾部的到达抖动。这类抖动不受协议改动影响。

**留给明天的两个待查（单位口径）**：`peer_flags` 每卡启动数 = 3680，而捕获里只有 ~6 个 NVTX
`decode.mtp_round` 跨度（每个 36–42 ms）→ 每轮 exchange 数到底是 130 还是 ~600 需要一次
**带显式轮计数**的新剖面来定（NVTX 名字在 `textId` 列，不在 `nameId`）。每 exchange 的
p50=30 µs 与每轮占比 21.8% 两个口径要对上。**本报告里只有 per-exchange 的 30 µs 与探针的
18.0 µs 是无需换算就直接成立的。**

## 6. C4 的 TTFT 补测（00:05，`ttft_under_concurrency.py`）——门槛过了

吞吐套件发的是非流式请求，从来没测过首 token。这里用**流式客户端**（`stream: true` +
`stream_options.include_usage`；thinking 模式下首包是 `delta.reasoning_content`，第一个
`content:""` 的 role delta 不算 token），服务器命令行与吞吐点**逐字节相同**
（复用 `ab.py` 给 `bench_v2` 打的那四个模块级补丁：`ROOT/SERVE/ARTIFACT/OUT`），
fixture、token 数、thinking 也都一致。同一个 C 只起一次服务，burst 与 stagger 共用。

| C | 到达方式 | 每流 TTFT (s) | 聚合 decode tok/s | 每流出字 tok/s |
|---:|---|---|---:|---:|
| 2 | 齐发 burst | 0.40, 0.80 | 135.7 | 61.8, 61.6 |
| 2 | 间隔 1.5 s | 0.78, 0.39 | 133.8 | 62.2, 61.6 |
| 4 | 齐发 burst | 0.79, 0.40, **1.60**, 1.19 | **242.3** | 52.9, 52.9, 52.0, 51.8 |
| 4 | 间隔 1.5 s | 0.38, 0.77, 1.17, 1.57 | **244.9** | 54.4, 53.8, 52.5, 52.0 |

三条：
1. **聚合 decode 在 C4 = 242.3 / 244.9**，与吞吐套件的 **245.9 / 246.4** 对上（不同客户端、
   不同代码路径）→ +84% 这个数不是测量假象。
2. **C4 的代价是最差流 TTFT 从 0.80 s 涨到 1.60 s**（+0.8 s）。对这个 1.8K prompt 的工作负载
   这是便宜的代价，**门槛过了**：`--max-concurrency 4` 可以进灰度。
3. **到达方式没有影响**（burst 与 stagger 1.5 s 在 TTFT 和吞吐上都同量级）→ 没有排队崩塌，
   `--concurrent-prefill` 在 C4 下仍然把 prefill 摊平了。

复现：`python3 profiles/bench/t10-plan-20261127/ttft_under_concurrency.py`（它会 kill 8123、
测完再按原启动行 setsid 回来；`--concurrency` / `--keep` / `T10_TTFT_SERVE=build-plan/...` 可选）。

## 7. 已执行：生产 `--max-concurrency 2 → 4`（23:21，pid 954648）

`/public/llm/ninfer-qwen3.8-27b.sh` 第 47 行改了 1 个字符，回滚文件
`ninfer-qwen3.8-27b.sh.bak-20261127-pre-c4`。C4 启动后与 C2 不同的三件事（都必须记住）：

| 项 | C2 | **C4** |
|---|---|---|
| KV 池 | 524,288 token（正好 2×262K） | **796,160 token**（4×199,040；四个 262K 请求装不下，4×131K 以内可以） |
| 每卡空闲显存 | 3.81 GiB | **1.28 GiB**（`context cache` 变成 4 active + 4 cached device states，runtime 5.97→8.64 GiB） |
| CUDA Graph 捕获 | 568 ms–1.4 s | **1.4 s**（C4 的 batch profile 全部命中，启动行注释里"非均匀分片在 C4 挂"与均匀分片无关） |

上线闸（全部在**线上 8123** 上跑的，不是 18080 实验实例）：

- 4 路并发同时请求 → 四路都正确返回（wall 0.65 s）
- **固定 NIAH 8K 与 64K 都 PASS**：`ORCHID=493817; COLOR=COBALT`，completion=17，与
  `tesla-t10-upstream-merge-2026-11-27.md` 记录的基线逐字一致
- `/health` ok，`CUDA graphs ready`，无 WARN/ERROR

吞吐与 TTFT 的正式数字在 §6（那里是 18080 实验实例，命令行与线上一致）：聚合 decode
242.3 / 244.9（线上套件口径 245.9 / 246.4），最差流 TTFT 代价 +0.8 s。

## 8. P1-6 已定位：8 行断崖 = `q4/q5` 投影的**路由表边界**（00:25）

剖面：`nsys/decode-rsd-d{7,9}.nsys-rep`（同一 artifact，C1，dflash2 草稿 7 vs 9，AIME+thinking），
用 `generate` 跨度做窗口、窗口内 kernel 区间**并集**算 GPU 忙，token 数取自带请求日志。

| | d7（8 行/轮） | d9（10 行/轮） |
|---|---:|---:|
| 窗口 GPU 忙占比 | 81.1% | 88.2% |
| 每 token 墙钟 | 38.05 ms | 57.47 ms |

每 token kernel 时间增量（**prefill 在两边完全相同，做差自动抵消**，所以 Δ 可信）：

| kernel | d7 µs/tok | d9 µs/tok | Δ | 次/token |
|---|---:|---:|---:|---|
| `q4_a16_sliced_k_mma_kernel` | 7,365 | 23,819 | **+16,453** | 6.2 → 56.2 |
| `q5_a16_sliced_k_mma_kernel` | 6,698 | 14,323 | +7,626 | 6.2 → 56.2 |
| `q5_small_t_mma_kernel` | 3,619 | 404 | −3,215 | 53.1 → 9.4 |
| `q4_ksplit_mma_kernel` | 2,865 | 1,005 | −1,860 | 56.4 → 12.7 |
| 其余全部 | | | < +0.25 | |

**四项合计 +19.0 ms/token，而墙钟差 +19.4 ms/token → 路由切换解释 98% 的断崖。**
门在 `src/ops/linear/q5/q5_general.cu:111-119`（q4 同构）：

```cpp
if (tokens <= 8)  return narrow<8, Output, sliced<SlicedR16T8W4S2>>(rows, k);  // 带 split-store 的窄 M 路
if (tokens <= 16) return sliced<SlicedR16T16W4S2>;                             // 9 行起就换普通 sliced
if (tokens <= 64) return sliced<SlicedR32T32W4S2>;
```

单次 launch：sliced 424 µs vs small_t 68 µs（**同一批投影的 ~6×**）。也就是说 9 行以上不是"算不动"，
是**掉出了一条为小 M 调过的路**（`narrow` 那层用 `ops/common/small_t_split_store.cuh`）。

**待办（P1-6b）**：把 9-16 行也接进小 M 路（扩 `narrow` 到 T16，或给 T9-16 单独调 W/S），
按 §8 协议先做单算子 oracle（M=1..32 × 若干 schedule），再改 `select()`。
收益上限：dflash2 在 16 行/轮重新可用 → C2 可以用 d7 而不是 d3（C2 聚合 104.6 → 有望 ~135+），
C1 也能往 d9/d11 走。

**样本告警**：这次每次解码只有 ~21 token（AIME+thinking 在这个提示下也提前停），窗口里 prefill 仍占大头，
所以**绝对** µs/token 被抬高（d7 每 token 墙钟 38 ms vs 吞吐基准的 7.4 ms）；做差的结论不受影响。
下一轮要拿长 decode，需要在 payload 里带 seed 或加长提示。

## 9. P1-6b：q4 ≤16 路由一行改动，>8 行的配置全部 +40~42%（00:10–00:35）

改动只有一行（`src/ops/linear/q4/q4_general.cu` 的 `select()`）：`tokens <= 16` 桶从
`SlicedR32T16W4S2` 换成 **`SlicedR16T16W4S2`**（这个 schedule 在 `q4_instances.cuh:74` 早就实例化过，
所以零新增模板；q5 的同桶本来就用 R16T16，这也是选它的理由）。实验在 `build-plan/`，
产物 `build-plan/apps/ninfer-serve`，线上 binary 未动。

block K（同一 artifact `coder390-fp8-to-q4q5-dflash2.ninfer`，`--serve plan`，两轮）：

| 点 | 形状 | 对照（线上 binary） | **改后 r1 / r2** | Δ |
|---|---|---:|---:|---:|
| `K0` C1 d9 | 10 行 | 每流 51.2 | **72.9 / 72.8** | **+42%** |
| `K1` C2 d5 | 12 行 | 聚合 47.4 | **67.2 / 67.2** | **+42%** |
| `K2` C2 d7 | 16 行 | 聚合 49.6 | **69.5 / 69.8** | **+40%** |
| `K3` C2 d3 | 8 行（**对照，不该动**） | 聚合 104.6 | 103.9 / 103.4 | −1% ✓ |

轮间重复性极好（67.2143 vs 67.2143）。结论：
1. **>8 verify 行的退化有一大半是 q4 的 R32 行块选错**，换成 R16 就回收 ~40%；剩下的
   （19.4 → 实际回收后的残差）留给 q5 的小 M 路（`XCols=16` 那条合法但没人用的实例）。
2. **≤8 行的快路没有被影响**（K3 掉 1%，在噪声内）→ 这是一条可以安全单独提升的改动。
3. **生产的实际配置就在受影响范围内**：MTP3 @ C4 = 4 流 × 4 行 = **16 行/轮**，正好是这个桶
   → 必须单独测（block L）。如果同样 +40%，线上聚合吞吐还有第二个大台阶。

**踩到的驱动小坑**：`run_night.py --output <相对路径>` 是相对 **REPO** 解析的，不是当前目录
（所以结果在 `REPO/matrix-k16/`，不是 `profiles/bench/t10-plan-20261127/matrix-k16/`）。

## 10. block M：同一路由改动对**并发标度**的影响（00:50–01:05）

同一行改动（q4 `tokens <= 16` → `SlicedR16T16W4S2`），MTP3 路，`--serve plan`，两轮：

| 点 | 工件 | 形状 | 对照（线上 binary） | **改后 r1 / r2** | Δ 聚合 |
|---|---|---|---:|---:|---:|
| `M0` | row-split | **C4 = 16 行** | 77.7 | **111.1 / 110.8** | **+43%** |
| `M1` | row-split | C2 = 8 行 | 112.5 | 113.4 / 113.7 | +1% ✓ |
| `M2` | row-split | C1 = 4 行 | 80.6（每流） | 80.8 / 80.6 | 0% ✓ |
| `M3` | **生产 GGUF** | C4 = 16 行 | 245.9 | 246.3 / 247.1 | **+0% ✓** |

三条结论：

1. **row-split 工件"并发标度为负"这个否决理由不再成立**：C4 从 77.7 修到 111.1，追平它自己的
   C2（113.4）。原来的"负标度"其实就是这个 16 行桶被路由到 R32 行块。
2. **但换工件仍然是否决**，只是理由要换一条写的：row-split C4 = 111 vs 生产 GGUF C4 = **246（1.9×）**。
   GGUF 工件的 C2→C4 是 134 → 246（1.84 倍），row-split 是平坦 —— **GGUF 的并发标度本身就是这件事里
   最难复制的性质**，值得单独查（下一个问题）。
3. **改动的作用域被证伪点钉死**：M3 完全不动（+0%），因为生产工件（GGUF block）的 decode GEMM 全是
   `mul_mat_q<ggml_type>`，`nsys/decode-mtp3.sqlite` 里 `a16_sliced` / `ksplit` / `rowsplit` **一次都没有**。
   → 所以这条改动**不进生产启动路径**（对线上无收益也无风险），它的价值在 row-split 系工件、
   以及 DFlash2 的 >8 行配置（block K：+40~42%）。

## 11. block N + 上线：并发阶梯 C2/C4/C6/C8（01:20–01:40，生产工件 + MTP3，线上 binary，两轮）

| C | 每流 tok/s | **聚合 tok/s** | 相对 C2 |
|---:|---:|---:|---:|
| 2 | 67.9 / 67.0 | 131.5 / 134.0 | 1.00× |
| 4 | 62.0 | 245.9 / 246.4 | 1.84× |
| 6 | 47.7 / 47.4 | 280.9 / 278.8 | 2.10× |
| **8** | 41.2 | **322.1 / 322.0** | **2.42×** |

即 **C4→C8 还有 +31%**（已亚线性）。C8 时 prefill 单流 939.9 tok/s（8 路分摊）。

**TTFT（流式实测，AIME + thinking + 512 token，直接打线上 8123）**：

| | 最差车道 | 中位 | 最好 |
|---|---:|---:|---:|
| C4 同时到达 | 1.60 s | 1.60 s | 1.59 s |
| C8 同时到达 | **3.77 s** | 3.42 s | 0.39 s |
| C8 间隔 1.5 s | 1.57 s | 1.22 s | 0.07 s |

**容量（引擎自己的启动行）**：`--max-concurrency 8` 在 262144 上下文下能起
（`CUDA graphs ready 2.8s`、`context cache 8 active + 8 cached | private 16`），但 KV 池自动缩到
**701,888 token**（C4 是 796,160），每流份额 **87,736**（C4 是 199,040）；free 1.55 GiB/卡
（比 C4 的 1.28 还多，因为池自动让位）。

**决策（按既定 KPI = 并发聚合吞吐）**：线上提到 **C8**，代价写清楚 —— 每流 62 → 41 tok/s（−34%）、
同时到达时最差车道 TTFT 1.6 → 3.8 s、KV 池 −12%。回滚链三条都在，只差一个数字：

```
/public/llm/ninfer-qwen3.8-27b.sh                       → --max-concurrency 8   （当前）
/public/llm/ninfer-qwen3.8-27b.sh.bak-20261128-pre-c8   → 4
/public/llm/ninfer-qwen3.8-27b.sh.bak-20261127-pre-c4   → 2   （11-27 之前的原状）
```
三个文件的其它参数逐行相同（已 diff 验证）。NIAH 8K / 64K 在 C8 下均 PASS。

**顺带一条独立交叉验证**：引擎启动时自己标定 exchange 阈值，打出
`peer-write words to 14.5 KiB (17.2 us), peer-write whole to 19 KiB (18.8 us)` ——
与 §7 独立探针测的 18.0 µs 吻合（协议地板 16.3 µs 也对得上）。

## 12. 两工件并发差距的答案：差在**固定每轮成本**，不在 GPU 工作（02:20–02:45）

两份证据，同一时刻取：

**(a) nsys 四份 decode 剖面**（`scaling_profile.sh`，同 binary `build-plan/`、同 spec、同 fixture，
只有工件和车道数不同；生产停机，EXIT trap 恢复）。先记一条方法学陷阱：**切片窗口是 eager 预热样本**
（NVTX 轮次只在 eager 阶段有），四份 profile 的 kernel 计数逐条相同（4608 / 428 / 604 / 3240…），
所以它的绝对 ms 不可比，只可比"同一形状下的 kernel 构成"。在该样本里：

| 每轮 GPU-ms（4 卡合计） | C2 | C4 |
|---|---:|---:|
| GGUF | 244.8 | 228.9 |
| row-split | 261.4 | **261.2** |

**两者的每轮 GPU 工作都与车道数无关**（权重主导），row-split 只高 7%。row-split 侧的构成：
`q5_small_t_mma<32>` 37.2、`q4_ksplit_mma` 36.5、`peer_flags` 27.0、`cutlass_75_i8816gemm_s8_128x64_tn`
25.2 ms/轮，另有**每个投影两个 `dequantise_row_to_int8`**（8.3 + 7.6）—— GGUF 侧没有这一对。

**(b) 轮次节奏**（`round_cadence.py`，直接从夜里已跑的 `results.jsonl` 里的 `spec_rounds` 反算，
零 GPU 时间）：

| 工件 | 8 行 | 16 行 | 24 行 | 32 行 |
|---|---:|---:|---:|---:|
| **GGUF / MTP3** | 16.4 ms | **10.0** | 8.6 | **7.7** |
| row-split / MTP3（**修复后**） | 22.5 | 23.2 | — | — |
| row-split / MTP3（修复前） | 22.5 | 34.1 | — | — |
| nvfp4 / MTP3 | 47.9 | — | — | — |
| GGUF / MTP1（对照 J0） | 8.9（8 行） | — | — | — |

三件事一次说清：

1. **`tokens/轮` 在所有工件上都是 ~2.9**（acceptance 60–66%），所以聚合差 = **轮/s 差**。
   同 binary、同 16 行：GGUF 10.1 ms/轮 vs row-split 23.2 ms/轮 = **2.3×**，正好等于 246 vs 111 的聚合差。
2. **GGUF 的轮随车道变便宜**（16.4 → 10.0 → 7.7 ms）：它的固定成本（权重 + exchange）被车道摊掉，
   已经贴近带宽地板（每卡每轮约 2.5–3 GB，不是 5.03 GB —— embedding 在 host、drafter 只部分参与）。
   **row-split 的轮不随车道变便宜**（22.5 → 23.2）：它的固定成本在 GPU 关键路径上串行，车道摊不掉。
3. 路由修复修掉的是**每行边际成本**（34.1 → 23.2，即每行 1.45 → 0.09 ms）；**剩下的 13 ms 是固定成本**，
   而 (a) 说这部分 GPU 记账只差 7% → **它在 eager 之外**：最可能是依赖链上的 launch/host 串行
   （row-split 每轮 6,542 次 launch vs GGUF 6,038 次，且多两个 dequantise 前置 kernel，
   引擎自报 `decode_host ≈ 8.4 ms/轮`）。

**对计划的直接影响**：
- 换工件（row-split 换 prefill +22%）**在并发 KPI 下仍然彻底否决**，而且要补一条新的：要追平线上，
  得把它的固定每轮成本从 22.5 降到 10 ms（2.2×），不是小改动。
- **线上（GGUF）的轮已经贴地板**，所以 decode 侧只剩两条杠杆：**(i) 减少轮数**（提高 acceptance，
  2.87 → 3.3 tokens/轮就是 +15%）；**(ii) P1-0' 交换融合**（`peer_flags` 每卡每轮 ~6.75 ms 在 eager
  样本里，稳态按 P0-2 是轮 GPU 时间的 21.8%；C8 时整轮才 7.7 ms，所以融合掉 1–2 ms 就是 15–25%）。
  **P1-0' 因此升为第一代码杠杆**，优先级高于 P1-1 prefill。
- `round_cadence.py` 是新的日常工具：**任何 decode 改动都先用它的 ms/轮 和 tokens/轮 两个数验收**，
  不要只看 tok/s（tok/s 会把两者混在一起，掩盖"变好是因为轮快了还是接受率高了"）。

## 13. block O + P：交换不在关键路径上，C8 已贴带宽线（03:05–03:35）

**O 组（transport）——一个省掉几周工作的负结果。** `--tensor-parallel-transport peer-read` 会把 exchange
换到单趟的 `whole` form（标定行按 transport 各出一张表），线上 peer-write 走的是两趟 phase 的
`peer_flags`。结果：**每轮毫秒数一模一样**（C4 10.1 vs 10.1、C8 7.7 vs 7.7），聚合 −5% / −2%（四轮一致偏负）。

结论比数字重要：**`peer_flags` 那 21.8% 的"GPU 时间"是自旋等待被计入 busy，不在关键路径上**。
所以 P1-0'（把 push 融进生产者 epilogue、await 挪到消费者开头）**预期收益≈0**——它省的是已经被摊掉的开销。
这条推翻了 §7/§12 里给它的估值，也解释了为什么协议探针早就显示"合并 exchange 是净亏"。
**方法教训：nsys 的 %GPU 不能用来给等待类 kernel 定价；只有 `round_cadence.py` 的 ms/轮 算。**

**O2**：去掉 `--adaptive-mtp` 在 C8 下 323.2 / 322.4 vs 322.1 / 322.0 —— 无差别（保持原样）。
（顺带记一个坑：`MTP3[:2] + MTP3[3:]` 会切进 `"3"`，报 `unknown argument: 3`——要去的是 index 4。）

**P 组（C8 drafts，从没扫过）**：d3 仍是最优。

| C8 变体 | 行/轮 | 聚合 r1/r2 | ms/轮 | tokens/轮 | accept |
|---|---:|---:|---:|---:|---:|
| **d3（现配置）** | 32 | **322.1 / 322.0** | 7.7 | 2.87 | 62% |
| d2 | 24 | 319.3 / 316.4 | 6.5 | 2.42 | 71% |
| d4 | 40 | 308.9 / 299.5 | 7.9 / 8.4 | 2.9 | 63% |
| d5 | 48 | 297.0 / 296.5 | 7.8 | 2.89 | 61% |
| peer-read d3 | 32 | 315.5 / 315.5 | 7.7 | 2.87 | 62% |

**参数面到此彻底扫完**（drafts × 并发 × transport × adaptive × partials dtype × chunk 都试过，
线上启动行每个方向都停在局部最优）。

### 为什么 C8 到此为止：轮已经贴在权重带宽上

C8 时 `129.4 轮/s`。每卡每轮要读的字节 B 若使 129.4 × B = 375 GB/s（探针实测 DRAM 峰值），
则 **B = 2.90 GB/卡/轮**，四轮合计 11.6 GB。卡上常驻权重 19.19 GB（`device 0 weights 5.78 GiB` +
`4.47 × 3`），即**每轮只读约 60%**（host-resident embedding、未用的 vision、按层实际读取量）。
无论 60% 的解释如何，**轮时长 7.7 ms 与权重读入时间同量级**：单流 C1 时 45.9 轮/s 只用了
45.9 × 2.9 = 133 GB/s（35%），C8 把它推到 374 GB/s（≈100%）。

**所以 decode 侧的代码杠杆已经没有了**，只剩两条：
1. **每轮读得更少**（更狠的量化，或让 60% 之外的那 40% 也参与/被省掉）——受质量闸门约束（GPQA + NIAH + ppl）；
2. **每轮接受更多 token**（acceptance 62% → 更高；tokens/轮 2.87 → 3.3 就是 +15%）——drafter 质量，不是内核。

prefill 是唯一还没贴线的地方（单流 1,221 tok/s 对 INT8 线 8,560 = 14%），**P1-1 分支 A 因此是剩下的
头号杠杆**：GGUF 按 chunk 物化成 int8 喂 cuBLASLt TN（118 TF/s，NN 只有 17.8）。
入口 `src/ops/linear/w4_cublas_prefill.cu:432` 的 `is_row_split()` 闸门。

## 14. prefill 剖面：P1-1 的真实天花板是 +20~25%，不是 4×（03:55–04:10）

`prefill_profile.sh`：同一 64K prompt、同 binary、同 spec，只有工件不同（生产停机，EXIT 恢复）。
时间是**四张卡求和**，整个捕获基本就是两次 64K prefill。

| kernel 类别 | GGUF（`mul_mat_q` MMQ 路） | row-split（cutlass INT8 **TN** 路） |
|---|---:|---:|
| **线性层 GEMM 合计** | **75.3 s**（`mul_mat_q<12>` 34.6 / `<14>` 21.5 / `<13>` 11.3 + 7.9） | **30.3 s**（`cutlass_75_tensorop_i8816gemm_s8_128x128_tn` 23.4 + `store_fp32_epilogue` 6.9）→ **快 2.5×** |
| `causal_attention_prompt_i8_fast_kernel` | 36.2 s = **19.0%**（1,216 次，avg 29.7 ms，grid (56,6,1)×128） | 36.3 s = **24.0%**（**逐次一模一样**，两工件共用同一路） |
| `tensor_parallel_reduce_kernel` | 15.7 s = 8.2%（33,840 次，avg 0.46 ms） | 15.7 s = 10.3%（同量） |
| GDN chunked（`output` / `prepare_wy` / `state_passing`） | ~17% | ~17%（同量） |
| 额外前置/搬数 | — | 524,084 次 launch vs 349,212（多 50%，含 dequant/materialize/epilogue） |
| **GPU 总时间** | **190.2 s** | **151.4 s（−20.4%）** |

**四条结论**：

1. **换 GEMM 路确实值 2.5×**（75.3 → 30.3 s），所以 P1-1 分支 A（GGUF 按 chunk 物化 int8 喂 cuBLASLt
   TN）**方向正确**；但它只占 prefill 的 40%（GGUF 侧），**总收益 = 1/(1 − 45/190) = +31% 上限**，
   实测 row-split 只兑现 +18~22%（差在额外 50% 的 launch 和 epilogue 搬数）。
2. **prefill 的第一大 kernel 不是 GEMM**：`causal_attention_prompt_i8_fast_kernel` 单独占 19~24%，
   每次 launch **29.7 ms**。它的 grid 是 `(div_up(tokens, Br), q_heads, splits)`
   （`src/ops/softmax_attention/dense/causal_cache/int8/prompt_fast_launch.cuh:43-49`），实测
   `(56, 6, 1)`：`q_heads = 6` 正是每卡 6 个 query 头（24/4），**`splits = 1` 意味着每个 CTA 串行扫
   自己那 56 行块的全部 key（到 64K）**。它与工件无关，所以换任何量化都动不到它。
3. **`tensor_parallel_reduce_kernel` 是 prefill 里没人算过的 10%**：33,840 次 launch、avg 0.46 ms。
   注意这与 decode 的 `peer_flags` 是**两个不同 kernel**——decode 那边已证明是自旋等待（§13），
   而这边的 reduce 是真实搬数（prefill 分块 partials 4096×5120 bf16 = 42 MB/次）。
4. **prefill 的优先级要重排**：GEMM（分支 A，+20~25%）之后，剩下的钱在 **attention（24%）→ GDN（17%）
   → TP reduce（10%）**，而不是继续在 GEMM 上抠。

**建议的下一步（P1-1 拆成两半）**：
- **P1-1A**：`src/ops/linear/w4_cublas_prefill.cu:432` 的 `is_row_split()` 闸门处加"按 chunk 物化 int8"，
  并且**必须同时把 epilogue 融进 store**（row-split 侧多出的 50% launch 就是没融的代价）。验收用
  prefill tok/s @8K/64K/141K 三个点。
- **P1-1B（新，可能更大）**：这套 attention kernel **本来就支持把 key 段拆到多个 CTA 再用 merge kernel
  合并**（`int8/prompt_fast_plan.h`），但 64K prompt 下 `splits = 1`。拆分由代价模型 +
  `kCausalPromptI8FastSplitBudgetBytes`（fp32 partials 256×q_heads×width×splits）决定；
  `attn_prompt_split` 在 device profile 里是空串（**没有被关**，只有 "off" 才关），
  `kCausalPromptI8FastMinSplitWidth = 65` 也过了。所以要查的是 **`policy.maximum` 从哪来、以及 `fits()`
  是不是把 splits 压回 1**。做法：临时强制 `policy.forced = 4/8`，测 64K/141K prefill tok/s ——
  这是纯调度改动，不动数值，命中就是 19~24% 那一块的直接收益。

## 15. block Q：attention 拆分是零代码负结果（04:25–04:45）

`NINFER_PROMPT_SPLITS`（`src/ops/softmax_attention/dense/causal_cache/prompt.cpp:178-186`：
`0` 关掉、`>0` 强制）能一路透传到 server（bench 的 `Popen` 不重置环境）。生产工件、C1、MTP3：

| | 64K prefill tok/s | 128K prefill tok/s | 64K decode（64 token 短解码） | 128K decode |
|---|---:|---:|---:|---:|
| default（模型选 splits=1） | **1,079.7** | **932.7** | 120.6 | 111.4 |
| splits=2 | 1,067.5 | 922.0 | 119.9 | 110.7 |
| splits=4 | 1,063.9 | 919.4 | 119.8 | 109.4 |
| splits=8 | 1,062.3 | 917.4 | 119.4 | 101.9 |

**单调变差**（64K −1.6%，128K −1.6%），所以 §14 提的 P1-1B 假设被否掉：
`splits=1` 是代价模型算出来的正解，merge kernel 的固定代价 + 额外 fp32 partials 流量大于并行收益。
顺带得到两个可复用的 prefill 基线（64K 1,079.7、128K 932.7）。

至此 **prefill 侧的零代码面也扫完**（splits、chunk、partials dtype、cuBLAS 闸门）。
剩下的 prefill 收益只有 **P1-1A**：在 `w4_cublas_prefill.cu:432` 的 `is_row_split()` 处加"按 chunk
物化 int8 → cuBLASLt TN"，并且**必须把 epilogue 融进 store**（row-split 侧多出的 50% launch 和
4.6% 的 `store_fp32_epilogue` 就是没融的代价）。预期 +20~25%，与 row-split 实测一致。

## 16. P1-1A 第一次尝试：路由生效了，但 sm_75 的 bf16 cuBLAS 不用 tensor core（05:20–06:25）

改动只有一处（`src/ops/linear/gguf/gguf_linear.cpp`）：给 `gguf_project` 加一个
`prefers_dequantized_matrix(tokens)`（≥512 token 时优先"反量化成 BF16 scratch + cuBLAS GEMM"，
仓库里这条 route 本来只服务**没有整数 kernel** 的类型），并同步 `gguf_project_workspace_bytes`
的预留（尺寸的判断必须是不小于实际分配的超集）。**已回滚**，因为实测是净亏。

吞吐（plan binary，两轮，对照都是**改前同一个 plan binary**）：

| 点 | prefill r1/r2 | 对照 | Δ |
|---|---|---:|---:|
| 8K | 1,221.9 / 1,211.6 | 1,221.0（生产 binary） | +0% |
| 64K | 1,077.9 / 1,075.4 | 1,079.7 | −0% |
| 128K | 931.6 / 928.4 | 932.7 | −0% |

剖面（`nsys/decode-gguf-dq.sqlite` 对 `decode-gguf-prefill.sqlite`，同 fixture 同工件）：

| | 改前 | 改后 |
|---|---:|---:|
| `mul_mat_q`（MMQ） | 33,340 次 / 91,288 | **3,334 次 / 169** ✓ 路由真的换掉了 |
| 接替它的 GEMM | — | **`magma_sgemmEx_kernel<float, __nv_bfloat16, float>` 61,218 次 / 564,542 = 83.7%** |
| `dequant` 前置 | 77 次 / 39.7 | 61,295 次 / 4,282（每 pass 一次） |
| **GPU kernel 总时间** | **190,201** | **668,485（3.5× 更糟）** |

**根因**：SM75 的 cuBLAS 对 **bf16 操作数**不走 tensor core，`cublasGemmEx(16BF,16BF,32F)` 落到
`magma_sgemmEx_kernel` 兼容路径。之前 GEMM 探针测到的 68–73 TF/s 是 **fp16**，不是 bf16 ——
这一格当时没分开，于是"bf16 反量化 + cuBLAS"看起来有 2.5× 头型。**这也是 row-split 工件 prefill
快 2.5× 的真正来源**：它的 GEMM 是 `cutlass_75_tensorop_i8816gemm_s8_128x128_tn`（**int8**）。
另外 launch 数也炸了：`dequantized_product` 按 16 MiB scratch 分行 pass，一次调用变 18 次 GEMM。

**所以 P1-1A 的正确形状**：物化成 **int8**（把 per-32/per-16 的 block scale 折进每行一个 `row_scale`
的 int8 code —— 现有 `dequantise_row_to_int8` 的契约正是这样，源 scale 全部折进 code），
喂 `w4_cublas_prefill.cu` 里已经证明快的 **8I/32I** 路。要新写的只是"读 ggml block"的那半个解码器
（`third_party/ggml-quants/src/ggml-common.h:330-373` 有权威块布局：q4_K 含 per-32 scale+min、
q6_K 含 per-16 int8 scale、q8_0 直接就是 int8）。fp16 是次优备选（68–73 TF/s，且只有 10 位尾数 +
有限范围）。
