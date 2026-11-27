# Tesla T10 ×4（SM75）跑 Qwen3.8-27B：硬件极限、现状差距、以及 V100/vLLM/fastllm 的可借鉴机制

调研日期：2026-11-27。主机 `wsdev`（4 × Tesla T10 16 GB，TU102GL，`sm_75`，PCIe Gen3，无 NVLink），
CUDA 13.4，`-DCMAKE_CUDA_ARCHITECTURES=75`，被测树 `/public/src/ninfer-t10`（`8defe44a`）。

标注：**【实测1127】**= 本轮在该机直接测得（原始记录 `profiles/probe-20261127/`）；
**【实测1115】**= 2026-11-15 的探针记录（`profiles/probe-20261115/`，本轮复核了其中带宽/张量核部分）；
**【文档】**= 仓库内既有测量报告；**【推断】**= 由上述数字推导，标注了公式与前提。

本轮没有改动任何内核；只做了测量、代码走读与外部对照。
姊妹篇：`docs/t10-decode-survey.md`（2026-11-15，指令边界与通信包络的原始出处）。

---

## 0. 十条直接结论

1. **prefill 的墙是"每次权重读取只喂 128 个 token"，不是算力，也不是搬数。** cuBLASLt 在
   `sm_75` 上用 **TN 布局**实测 **INT8 = 113–118 TFLOP/s**、**FP16 = 68–73 TFLOP/s**【实测1127】，
   即 INT8 只有 FP16 的 1.6×（不是指令线的 2×）；而 **NN 布局的 INT8 只有 17–18 TFLOP/s**，
   同一份权重换个布局差 **6.5×**【实测1127】。ninfer 的整数 A8 主循环 token tile 固定 128
   （`src/ops/linear_swiglu/q4cublas/cublas_prefill_gate.cpp:16` `kIntegerTile = 128`），
   实测 M=128 时 s8 只有 **50–57 TF/s**、且只跑到显存带宽的 **53–57%**；M≥1024 才进入算力主导区
   （111–118 TF/s）【实测1127】。四卡算力线是 **4×117 ÷ 54.7 GF = 8,560 tok/s**，
   实测 1,200 tok/s = **14%**（按 FP16 线 5,270 算是 **23%**）【推断】。
2. **decode 是纯带宽题，而且 rank 0 的份额把上限砍掉 19%。** q4lynn 权重 20.112 GB（平均 5.79 bpw），
   均衡分片每卡 5.03 GB ÷ 375 GB/s = **74.6 tok/s**；但实测启动日志里 device 0 = **5.78 GiB**、
   其余 4.47 GiB（`docs/performance/tesla-t10-upstream-merge-2026-11-27.md` 的 capacity 行）
   → rank 0 的串行线 **60 tok/s**。普通 decode 实测 47.9–48.5【文档】= rank0 线的 **80%**；
   MTP3 实测 96.6–99.7【文档 + 实测1127】= rank0×2.96 token/轮 线的 **55%**。
   补上 `--tensor-split`（`src/core/tensor_split.h:shares_beside_first` 正是为此写的）与
   lm head/MTP 份额，才是有意义的分母。
3. **并发才是差距最大的一维。** 普通 decode（4K）聚合 C1/C2/C4/C8 = 48.5 / 67.7 / 102.4 / 169.5
   【文档：`docs/performance/tesla-t10-mtp-concurrency-2026-11-15.md`】换成整轮墙钟
   = 20.6 / 29.5 / 39.1 / **47.2 ms**，**每加一条流的边际成本 = 8.9 / 4.8 / 2.0 ms**（递减但从不收敛）。
   而一条 4K 流的自身工作量只有 **~0.4 ms**（KV 读 34 MB + GDN state 读写 76 MB）【推断】。
   即便 C8，47.2 ms 对权重摊平后的 ~13.4 ms 线也只有 **57%**：
   权重已经被摊掉了，**贵的是 per-lane 的串行部分**（GDN verify、small-T attention、采样、图间空隙），
   这也是 "MTP3 在 C4 反而不如 C1" 的定量解释。
4. **长上下文的 prefill 衰减基本是算术，不是内核缺陷。** 每 token 注意力项 =
   `16 层 × 2 × 24 头 × 256 dim × L = 196,608·L FLOP`，加稠密 54.7 GF：
   2K +0.7%、8K +2.9%、32K +11.5%、64K +23%、141K +47%、262K +94%【推断】。
   1,161 tok/s（1.8K）按此折算到 141K 应得 **770 tok/s**，实测 **826**【实测1127】——
   说明长上下文里 INT8-QK/FP16-PV 的注意力内核效率与稠密 GEMM 相当，**不要在这里找瓶颈**。
5. **V100 引擎不是因为"架构更老所以更快"。** 同一 2K/512/MTP4 负载：4×V100 NVLink
   **312.1 tok/s**【文档：`ninfer-v100xN/README.md`】对 4×T10 QUASAR W4A8 **67.7 tok/s**
   【文档：`docs/performance/tesla-t10-v100xN-quasar-portability-2026-11-15.md`】= 4.61×。
   其中 **带宽 800/375 = 2.13×**，NVLink-vs-PCIe 只解释每轮 ~2.4 ms（1.06×），接受率相当
   → **剩下的 2.1× 是纯实现质量**：V100 侧跑在自己带宽线的 **79%**，T10 侧只跑到 **40%**【推断】。
6. **搬 V100 代码只能搬机制，不能搬指令。** 同一份 Volta `mma.m8n8k4` fragment 组织在 T10 上
   实测只有 **11.30 TFLOP/s = `m16n8k8` 的 12.7%**【实测1127 复核】，而且它在 sm_75 上**能编译通过**
   → 移植失败的方式是"默默慢 8 倍"，不是编译错误。1Cat 的 `qpn_pair_sm70.cuh`、
   `dflash2_fp16_m8_sm70.cu` 全是 `m8n8k4`，必须重写成 `ldmatrix + m16n8k8`。
7. **V100 侧最值得抄的是"批量 projection 覆盖 T9–64"**，即 MTP verify / 小并发批的物理形状区间
   （`1Cat-vLLM/csrc/sm70_turbomind/ops/*qpn*`、`nvfp4_volta_batch.cuh`）。
   ninfer 的 profile 里 NVFP4 仍有 **37% + 15%** 落在 `nvfp4_a16_mma_kernel`（未打包的 A16 路径）
   【文档：`profiles/bench/t10-quasar/quasar-w4a8-mtp4-2k-kernels_cuda_gpu_kern_sum.csv`】。
   但这条 QPN 路**已经搬过三次并停在 60.5 vs 默认 W4A8 的 67.6 tok/s**
   （`docs/performance/tesla-t10-turing-qpn-{first-stage,stage2,stage3}-2026-11-15.md`：
   向量化 codec +7.7%，paired SwiGLU 无收益，K split=2 与 quad-shuffle fragment 共享都回退）。
   **所以别再搬布局/包装层，剩下的 2× 在单算子的寄存器与指令调度里**（那三份报告自己的结论也是这句）。
8. **Marlin 的原型输给 MMQ 是前提问题，不是内核问题。**
   `src/ops/linear/gguf/ggml_marlin_sm75.cu:1-3` 自述 "No GGUF repacking"，4 warp / J=128 /
   smem stride 136，没有多 stage 流水；而 vLLM 的 Turing Marlin（上游已有
   `csrc/quantization/marlin/sm75_kernel_float16_{u4,u4b8,fe4m3fn,fe2m1f}_float16.cu`）
   是**repack 后权重 + lop3/prmt + `ldmatrix` + 4 stage**【文档】。
   fastllm 给了第三条路：**加载期把 GGUF 块拆成平面码/平面 scale**（`fastllm-gguf-planar*.cu`）
   专供 GEMV 顺序读，不改数值顺序【文档】。
9. **同机最强基线仍是 vLLM-2080Ti-Definitive，而且它赢在权重字节 + 草稿器，不是赢在 SM75 魔法。**
   4×T10 / TP4 / 262K：NVFP4 W4A16 + DFlash2/7 → **prefill 1,435–1,505，decode 217–221 tok/s**；
   同权重 MTP4 → prefill ~1,500–1,526，decode **123–126**；FP8 W8A16 MTP4 → decode **104–106**
   【文档：`vLLM-2080Ti-Definitive/profiles/4xT10/README.md`】。
   ninfer 现值：prefill 1,161–1,223（短）、1,097（56K）、826（141K），MTP3 96–100【实测1127】。
   **ninfer 未在任何 T10 报告里测过 `--spec dflash2`**（`src/serve/serve_options.cpp:500` 支持），
   这是 vLLM 侧最大的一项 decode 杠杆，成本只是一次 A/B。
10. **上下文/并发的墙按字节排：C4 × 262K 才撞显存，C1 × 262K 余量很大。**
    INT8 KV = **8,448 B/token/rank**，GDN state = **37.7 MB/序列/rank**【推断，来自 artifact 配置】。
    实测 C2 × 262K 用 4.43 GB/rank、free 3.81 GiB【文档】；C4 × 262K 需 8.86 GB/rank + 权重 5.78 →
    **必须降到 ~150K 或换 4-bit key 平面（`rk4v4`/`k8v4`）**。262K C1 的 decode 带宽线
    = 5.03 + 2.22 = 7.25 GB → **51.8 tok/s**（MTP3 线 153）【推断】。

---

## 1. 本轮实测

### 1.1 设备与互联【实测1127】

| 项 | 值 |
|---|---|
| GPU | 4 × Tesla T10 16 GB，`sm_75`，**56 SM**，15,930 MiB，L2 4 MiB |
| 共享内存/寄存器 | 48 KiB/块默认、**64 KiB opt-in**；65,536 寄存器/SM；**1024 线程/SM** |
| 时钟 | `cudaDevAttrClockRate` = 1,395 MHz；满载 1,575–1,590 MHz @140–152 W（150 W 硬顶，`-pl` 抬不动）【实测1115】 |
| 显存带宽 | 6,301 MHz × 256-bit → 理论 403 GB/s；**triad 实测 374.8–377.3 GB/s**（93%） |
| H2D / D2H | 12.4 / 13.2 GB/s（固定内存）【实测1115】 |
| P2P | 4 卡两两 `canAccessPeer` = yes，Resizable BAR 生效 |
| 同桥对（GPU0/1、GPU2/3，PIX） | 单向 **13.2 GB/s**，双向 **12.7 GB/s/方向**，32 KiB 拷贝 **3.5 µs** |
| 跨桥（PHB） | 单向 **10.3 GB/s**，双向 **9.9 GB/s/方向**，32 KiB 拷贝 **4.7 µs** |
| TP4 push 交换（1024 线程） | 1 KiB **15.9–19.3 µs**；20 KiB **28.5–47 µs**；80 KiB **62.6–111 µs**；256 KiB **181.7–321.7 µs**（区间是重复轮次间的抖动，约 2×，标定要用多次交错） |

### 1.2 张量核与 GEMM【实测1127】

`profiles/probe-20261127/hw_tc.log`（单卡预热后 event 计时）：

| 内核 | 吞吐 | 备注 |
|---|---:|---|
| FFMA FP32 | **11.12 TFLOP/s** | 56 SM × 64 lane × 2 × 1.59 GHz ≈ 11.4，Turing SM 只有 64 条 FP32 lane |
| `mma.m16n8k8` f16 → **f32** | **89.09 TFLOP/s** | SM75 的正路 shape |
| `mma.m16n8k8` f16 → f16 | 88.87 TFLOP/s | **不翻倍**（TU102GL 上 FP16 累加不加速） |
| `mma.m8n8k16` s8 → s32 | **177.53 TOP/s** | 真 INT8 张量核，= FP16 的 2× |
| `mma.m8n8k4`（Volta shape） | **11.30 TFLOP/s** | **12.7%**；在 sm_75 上能编能跑 |

`profiles/probe-20261127/cublas_{nn,tn,tn_tiles}.log`（cuBLASLt，FP16=FP32 累加，INT8=s8s32）：

| 布局 / M | FP16 TF/s | INT8 TF/s | INT8 权重侧带宽 |
|---|---:|---:|---:|
| **NN**，M=4096（N=34816,K=5120） | 71.05 | **17.80** | — |
| **TN**，M=4096 | 67.8–71.1 | **118.0** | — |
| **TN**，M=1024 | 71.7–74.4 | 110.7–111.3 | — |
| **TN**，M=256 | 48.2–58.3 | 85.7–93.4 | — |
| **TN**，M=**128** | **29.5–31.9** | **50.0–57.1** | 200–230 GB/s（**53–57% of triad**） |
| M=1（GEMV） | **390 GB/s** | 228 GB/s | int8 字节减半 → 折 456 GB/s FP16 等价 |

三条必须记住的推论【实测1127 + 推断】：

- **布局决定 INT8 生死**：同一 shape 的 NN→TN 差 6.5×。CUTLASS 的
  `cutlass_75_tensorop_i8816gemm_s8_128x128_tn_align16`（ninfer prefill profile 里的第一大内核）
  用的正是 TN，所以 ninfer 的 CUTLASS 路线本身是对的；任何自己写的 INT8 路径也必须落到
  N-major 权重 + 16 B 对齐上。
- **M=128 tile 处在带宽主导区**（55% 带宽 + 45% 算力利用率）→ 一个 4096-token 的 chunk 若按
  128-token tile 切，就把同一份权重读 32 遍。这与 TITAN 记录里 "MLP-down 560→808 ms" 同源。
- **decode 的 GEMV 已经能贴到 triad 带宽**（FP16 390 GB/s），所以"每卡每 token 读多少字节"
  是 decode 的第一变量，内核只要不掉到 60% 以下都不是第一瓶颈。

### 1.3 在线服务实测【实测1127】

被测：机器上正在跑的生产实例（`build/apps/ninfer-serve`，`--devices 0,1,2,3 --tensor-parallel
--tensor-split 1,1,1,1 --tensor-parallel-prompt-partials int8 --prefill-cublas --prefill-chunk 4096
--embedding-residency host --max-context 262144 --kv-dtype int8 --kv-capacity auto
--max-concurrency 2 --concurrent-prefill --decode-rounds-per-prefill 1 --spec mtp --draft-tokens 3
--adaptive-mtp --mtp-attention-window 4096 --vision`），greedy，每次请求带唯一 marker 行，
`cached_prefix_tokens = 0`。数字取自服务端 `--request-log-jsonl`（`/public/llm/qwen3.8-27b-ninfer.jsonl`）：

| prompt tokens | computed | prefill s | **prefill tok/s** | decode（短输出） | MTP 接受率 / token 每轮 |
|---:|---:|---:|---:|---:|---|
| 1,732 | 1,732 | 1.44 | **1,200** | 117.8 | 82.8% / 3.48 |
| 1,826 | 1,826 | 1.57 | **1,161** | 75.9–85.6 | 66.7% / 3.00 |
| 14,185 | 14,185 | 11.59 | **1,223** | 116.9 | 84.1% / 3.52 |
| 56,486 | 56,486 | 51.48 | **1,097** | 85.9 | 59.0% / 2.77 |
| 141,087 | 91,935 | 111.23 | **826** | 91.6 | 76.0% / 3.28 |

同一条日志里一条真实长请求（108K 上下文、8,049 token 输出）：prefill 650 tok/s（含前缀复用 55,996），
**decode 51.4 tok/s，接受率 55.6%，2.66 token/轮**。短输出的 100–118 tok/s 与稳态的 51–97 tok/s
不可互换，报告里必须分开写。

---

## 2. 模型架构与 roofline

### 2.1 结构（直接读 artifact 头 JSON，【实测1127】）

`/public/llm/models/qwen/ninfer-qwen3.8-27b/qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer`：

```
Qwen3_5ForCausalLM: hidden 5120, vocab 248,320（untied）, 64 层
  layer_types: 每 4 层 1 个 full_attention → 16 全注意力 + 48 linear_attention(GDN)
  attention:   24 Q 头 / 4 KV 头, head_dim 256, rope_theta 1e7, partial_rotary_factor 0.25（只旋转 64/256 维）
  GDN:         16 key 头×128 + 48 value 头×128, conv kernel 4
  FFN:         dense, intermediate 17408（无 MoE）
  max_position_embeddings 262,144
  + Qwen3_5MTP 头；+ 27 层 vision（hidden 1152）；DFlash2 变体是 5 层 drafter（configs/qwen3.8-27b-dflash2.ini）
```

工件统计：对象总参数 **27.781 B**，权重字节 **20.112 GB**（18.73 GiB），平均 **5.79 bpw**
（q4_k 6.08 GB / q6_k 6.49 GB / q5_k 3.51 GB / q8_0 3.68 GB）。
`text/output_head` = `248320×5120` q6_k = **1.043 GB**，`text/token_embedding` = 同形状 q4_k = 0.715 GB。

派生的每 token 数字（TP4，全模型）：

| 量 | 公式 | 值 |
|---|---|---|
| 稠密前向 FLOP/token | `2 × 27.4 B` | **54.7 GF** |
| 注意力 FLOP/token | `16 × 2 × 24 × 256 × L` | **196,608·L** |
| KV（BF16） | `16 × 2 × 4 × 256 × 2 B` | 65,536 B/token |
| KV（INT8 G64） | 同上 + 组 scale | ≈ 33,792 B/token（**8,448 B/token/rank**） |
| GDN state | `48 层 × 48 v头 × 128 × 128 × 4 B` | 151 MB/序列（**37.7 MB/rank**，读+写各一次/token） |

### 2.2 prefill 算力线

| 口径 | 每卡 | 4 卡 | 稠密线 tok/s（短上下文） |
|---|---:|---:|---:|
| INT8 张量核（指令线） | 177.5 TOPS | 710 | 13,000 |
| **INT8（cuBLASLt TN 实测）** | **117.5** | 470 | **8,560** |
| **FP16（cuBLASLt TN 实测）** | **68–73** | ~288 | **5,270** |
| 实测 ninfer（1,200） | — | 65.5 TF/s | **= INT8 线 14% / FP16 线 23%** |

注意力二次项（每 token 相对稠密的加成）：

| 上下文 L | 注意力 GF/token | 总 GF/token | 相对短上下文的 prefill 上限 |
|---:|---:|---:|---:|
| 2K | 0.40 | 55.1 | 1.00 |
| 8K | 1.61 | 56.3 | 0.97 |
| 32K | 6.44 | 61.1 | 0.90 |
| 64K | 12.9 | 67.6 | 0.81 |
| 141K | 27.7 | 82.4 | 0.66 |
| 262K | 51.5 | 106.2 | **0.52** |

对照实测：1,161（1.8K）→ 1,097（56K，预测 965）→ 826（141K，预测 770）。
**长上下文的 prefill 衰减 100% 由二次项解释**，注意力内核没有额外损失可找。

### 2.3 decode 带宽线

| 情形 | 每卡每 token 字节 | 线（375 GB/s） | 实测 | 达成率 |
|---|---:|---:|---:|---:|
| 普通，均衡分片（5.03 GB） | 5.03 GB | **74.6** | 47.9–48.5【文档】 | 64% |
| 普通，rank0 份额 5.78 GiB | 6.21 GB | **60.0** | 47.9–48.5 | **80%** |
| MTP3（2.96 token/轮，4K 上下文），rank0 | 6.21 GB/轮 | **179** | 96.6–99.7【实测1127/文档】 | **54–56%** |
| MTP3 长输出稳态（2.66 token/轮，接受率 55.6%，**108K** 上下文） | 6.21 + 0.91 = 7.12 GB/轮 | **140** | 51.4【实测1127】 | **37%** |
| +64K 上下文（KV 读 0.54 GB） | 6.75 GB | 55.6 | 44.0【文档】 | 79% |
| +262K 上下文（KV 读 2.22 GB），均衡分片 | 7.25 GB | **51.8** | 未测 | — |
| +262K 上下文，rank0 份额 6.21 GB | 8.43 GB | **44.6** | 未测 | — |

并发成本阶梯【推断，由 C1/C2/C4/C8 = 48.5 / 67.7 / 102.4 / 169.5 聚合（4K 普通 decode，
`docs/performance/tesla-t10-mtp-concurrency-2026-11-15.md`）换算成整轮墙钟】：

```
轮长(ms)   C1 20.6   C2 29.5   C4 39.1   C8 47.2
边际/条      —      +8.9     +4.8      +2.0      ← 递减，但永远下不到 0.4 ms 的工作量下界
固定部分     ≈13.4 ms 权重流送（可摊） + ≈3.4 ms 固定开销（128 次 TP 交换 ≈2.6–3.8 ms）
```

→ 单流已经跑到 rank0 线的 80%（不差），**聚合吞吐停在 57% 才是最大的可回收面**；
回收对象是 per-lane 串行部分，不是权重搬数。

### 2.4 显存墙（上下文 × 并发）

单卡 15,930 MiB。预算 = 权重（rank0 5.78 / 其余 4.47 GiB）+ workspace 826 MiB + GDN state 37.7 MB/序列/rank
+ KV 8,448 B/token/rank + 图/视觉/宿主开销。

| 配置 | 每卡 KV | 结论 |
|---|---:|---|
| C1 × 262K INT8 | 2.22 GB | 宽松；实测 C2 × 262K 用 4.43 GB/rank、free 3.81 GiB【文档】 |
| C2 × 262K INT8 | 4.43 GB | 当前生产配置，可跑 |
| **C4 × 262K INT8** | 8.86 GB | 8.86 + 5.78 + 0.83 ≈ 15.5 GB → **撞墙**，要降到 ~150K 或换 4-bit key 平面 |
| C1 × 262K BF16 KV | 4.30 GB | 可跑但白白多付 1 倍 KV 带宽（decode 线从 51.8 掉到 40.6） |

**结论：262K 单流不是显存问题；并发 4 路 × 262K 才是。** 想同时拿"长上下文 + 并发"，
方向是 key 4-bit（`src/ops/kv_cache/int8_g64_codec.cuh` / `d256_profile.h` 的 `rk4v4`、`k8v4`、
`nvfp4_group16`）而不是放弃 KV 量化。

---

## 3. ninfer-t10 现状：代码地图 + 差距定位

### 3.1 结构与路由（值得肯定的部分）

| 机制 | 代码位置 | 判断 |
|---|---|---|
| 架构 tier 显式建模（host/device 一致选择） | `src/ops/common/device_tier.h`、`device_tier.cu` | 干净，是合法的 arch 分支入口 |
| SM75 指令补齐与"数值不依赖数据范围"的 BF16/TF32→FP16 精确性论证 | `src/ops/common/sm75_mma.cuh:1-19`（m16n8k8 / m8n8k16；BF16 指数窗 [-17,15]、TF32 窗 [-14,15] 内走 TC，否则同 kernel 内 FP32 兜底） | 这是本项目最有价值的原创设计，别在移植时丢掉 |
| sm80 缺失指令的手工流水 | `src/ops/common/pre_sm80.cuh` | — |
| TP 传输形态 + 启动自标定门限 | `src/core/tensor_parallel.cu`：`words`、`peer-flags`(peer write)、`scatter-flags`、`scatter`、`whole`；`measured_copy_bandwidth()` 1188、band 合并 1095、自标定 1725–1785 | 机制齐全，缺的是本机标定稳定性（见 §3.5） |
| prompt partial 降位宽（FP32 / BF16 / **Q8 块**：32 值 1 scale） | `src/core/tensor_parallel.cu:51-111` | int8 partials 已是生产默认（本轮实测实例在用） |
| rank 份额补偿（rank0 额外工作 → 份额缩小） | `src/core/tensor_split.h:shares_beside_first`、`fill_shares`（含容量感知） | 有 API；生产实例用 `1,1,1,1`，README 的 C1 用 `0.8,1,1,1` → **缺一次 C2+CUDA Graph 下的份额扫描** |
| lm head 按 vocab 切给各 rank（按实测速度分配，其他 rank 回传 BF16 行） | `src/models/divided_head.cpp:23-92` | 已在做；但 `weights 5.78 GiB` 说明 MTP/共享专家/嵌入仍在 rank0 → 需量化 rank0 残余 |
| CUDA Graph 按 (batch size × frontier 类) 捕获；adaptive MTP 每个 verify 宽度一张 | `src/models/qwen3_5/program/graphs.cpp:340-400` | 覆盖并发 1..max_concurrency；宽度越多图越多 |
| KV 存储格式家族（INT8 G64 / rk8v4 / k8v4 / NVFP4 / E8-Hadamard 旋转 / 256 dim 专用 profile） | `src/ops/kv_cache/{d256_profile.h,int8_g64_codec.cuh,hadamard_d256.cuh,nvfp4_group16_codec.cuh}` | 与 vLLM 的 TurboQuant/TQK8V4 同代，不缺 |
| 长上下文 prefill 注意力：INT8 QK（m16n8k32→4×m8n8k16）+ FP16-PV(FP16 累加) + 64-key 双缓冲 + split-KV + 长行优先发 CTA | `src/ops/softmax_attention/dense/causal_cache/int8/prompt_fast.cuh:1-33` | 设计对路；实测只占 prefill 的 3.2–3.6%【文档】，与 §2.2 一致 |
| GDN 两阶段/chunked（prepare_wy_wu / state_passing / output；state_passing 有 16/32 value-strip 两种 tile） | `src/ops/linear_attention/gated_delta_net/{chunked/*,two_stage/*,recurrent.cuh}` | 用 `mma_tf32_bits`（在 SM75 上按 sm75_mma 的精确性规则退化为 FP16-TC/FP32），prefill 占 ~15%【文档】 |

### 3.2 prefill 侧：时间到底在哪

q4lynn（GGUF）路线的 Nsight 记录（`profiles/bench/t10-optimization/nsys/q4lynn-kernels.txt`）：

| 占比 | 内核 | 含义 |
|---:|---|---|
| **25.1 + 15.9 + 8.0 + 6.1 + 5.0 + 4.3 ≈ 64%** | `mul_mat_q<GGML_TYPE_Q4_K / Q6_K / Q5_K / Q8_0, J=128>` | GGUF 稠密 GEMM 走的是 vendored llama.cpp MMQ（`third_party/ggml-quants/src/ggml-cuda/mmq.cuh:195` 的 `turing_mma_available(cc)` 分支） |
| 5.4 + 4.9 + 4.3 + 2.8 ≈ 17% | `gated_delta_net::chunked::*` + `bf16_gdn_gating_proj_gemm_mma` | GDN |
| 3.2% | `causal_attention_prompt_i8_fast_kernel` | 注意力（与 §2.2 的算术一致） |
| 1.7 + 1.0% | `tensor_parallel_reduce_kernel` / `tensor_parallel_copies_kernel` | 通信 |
| 1.4% | `store_plane_*`、`quantize_*` | KV/激活量化与写出 |

row-split Q4/Q5 + cuBLAS 路线的对照（`profiles/bench/t10-fp8-convert/q4q5-bf16store-kernels_cuda_gpu_kern_sum.csv`）：

| 占比 | 内核 |
|---:|---|
| **16.4 + 3.7 + 3.2 ≈ 23%** | `cutlass_75_tensorop_i8816gemm_s8_{128x128,128x64,256x128}_tn_align16`（唯一的 INT8-TC 快路） |
| 11.9 + 8.1 + 4.5 + 3.2 ≈ 28% | `q4_a16_sliced_k_mma_kernel` / `q5_a16_sliced_k_mma_kernel`（FP16-activation 兜底） |
| 5.8 + 5.2 + 4.6 ≈ 16% | GDN 三阶段 |
| 5.3% | `store_fp32_epilogue` |
| 3.9 + 3.4% | `quantise_tokens_to_int8` + 权重 int8 化 |

定位结论【推断】：

1. **GGUF 路线的瓶颈是 MMQ 的 Turing tile 组合**：64% 时间在 `mul_mat_q`，按 §1.2 的数字
   （INT8 TN 117 TF/s 可用）反推，这批 MMQ 只发挥了 ~35–45% 的 INT8-TC 能力，
   且没吃到 N-major/对齐收益。要么把 q4_k/q5_k 在**加载期重排**成 MMQ/CUTLASS 都喜欢的布局，
   要么把 prefill 从 GGUF 路径整体换到 row-split + CUTLASS i8816（文档已证 +10～15%）。
2. **整数 A8 的 128-token tile 是明确的自我伤害**（`cublas_prefill_gate.cpp:16`）：
   M=128 时 53–57% 带宽 + 50–57 TF/s，1,024 token 以上才吃到 111–118 TF/s。
   `cublas_prefill_first_width()` 已经做了按 band/宽度的搜索，把它扩到 tile 宽度本身即可。
3. **~28% 的 Q4/Q5 A16 残留**（文档同样记录过）= 覆盖率问题，不是内核问题：
   需要逐 shape 记录残留 `(N,K,T,dtype)` 再 gate。
4. **GEMM 之外的 ~30%（epilogue / 量化 / GDN / store_plane）是"融合"的空间**：
   `store_fp32_epilogue` 5.3% + `quantise_tokens_to_int8` 3.9% + 权重反量化 3.4%
   完全可以在 CUTLASS epilogue 或 TP 交换 kernel 里顺手做完。

### 3.3 decode 侧：缺的是"打包 + 份额 + 覆盖"

- 现有证据（QUASAR/W4A8 decode 的 Nsight，`profiles/bench/t10-quasar/quasar-w4a8-mtp4-2k-kernels_cuda_gpu_kern_sum.csv`）：
  **37.2% + 15.2% 在 `nvfp4_a16_mma_kernel`（未打包 A16），7.3% 在 `nvfp4_a16_sliced_k`，19.8% 在
  `nvfp4_int8_grouped_kernel`（打包的那条）**。即 decode 的投影里 **2/3 时间还没走上打包的 QPN 路**。
  对应 V100 侧的 `nvfp4_volta_batch.cuh` / `nvfp4_volta_qpn_gemm.cuh` 覆盖 T9–64 的做法
  （`docs/performance/tesla-t10-v100xN-quasar-portability-2026-11-15.md` 已判定"值得移植，指令重写"）。
  **但这个移植已经做过三轮**（`nvfp4_turing_qpn.cu`，`NINFER_NVFP4_QPN=1`）：
  60.5 tok/s 对默认 67.6，stage3 的 K split 与 fragment 共享都回退
  【文档：`tesla-t10-turing-qpn-stage3-2026-11-15.md`】→ 注意这是 **QUASAR NVFP4 artifact 上的结论，
  不是生产 q4lynn 路线的结论**；q4lynn decode 从未有过 kernel 级 profile。
- **q4lynn（生产路线）至今没有一份 decode 的 Nsight**（只有 prefill）。§2.3 只能从吞吐反推。
  这是最该补的一次测量：`--spec mtp --draft-tokens 3`、单请求、`nsys` 一轮 verify 的
  per-kernel 时间 + 实测达成 GB/s。命令见 §8。
- rank0 残余（5.78 vs 4.47 GiB）：lm head 已被 `DividedHead` 切开，所以差值来自 MTP 头/共享专家/嵌入
  与 vision。**下一步应该是把"每 rank 每 token 读多少字节"直接打进 capacity 日志**
  （现在只有总量），否则份额优化无法验收。

### 3.4 并发侧：模型说清了该做什么

§2.3 的阶梯说明并发的问题不是权重（权重已被摊掉），而是**每条流的边际成本（8.9 → 4.8 → 2.0 ms，
而工作量下界只有 0.4 ms）**。
可怀疑的对象按代价排序：per-lane 的 GDN verify（`src/ops/linear_attention/gated_delta_net/recurrent.cuh`）、
per-lane 的 small-T attention（`.../causal_cache/int8/small_t*.cuh`、`bf16/small_t_sm75.cuh`）、
采样与 host 往返、以及图之间没有 overlap 的空隙。
对照：`docs/performance/tesla-t10-mtp-concurrency-2026-11-15.md` 明确记录
"多卡执行模型不做跨请求 prefill 批处理"，所以 64K C2/C4/C8 的聚合 prefill 一直是 ~1005 tok/s 不动。
`--concurrent-prefill` / `--decode-rounds-per-prefill`（生产实例已在用）只解决了"prefill 窗口里让已
admitted 流吐字"，没解决"prefill 本身合批"。

### 3.5 已知不稳的地方（会污染 A/B）

`docs/performance/tesla-t10-upstream-merge-2026-11-27.md` 记录：同一份 build 的两次标定
（引擎自标定 vs `ninfer-calibrate`，间隔 8 分钟）在 **11 个 key 上结论不同**
（`attn_i8_small/h24/*`、`gdn_two_stage/h48`、`q5_linear_add/*`、`q6_head/*`、`q8_ksplit/*`、`t2_i8_small/*`）。
**这些正是 decode/attention 的路由键** → 任何针对这些 key 的改动必须两次交错复测，
并把候选间的实测差（现在只有"几个百分点"的定性描述）落成表。

---

## 4. 同机基线 vLLM-2080Ti-Definitive + 上游 vLLM：具体抄什么

### 4.1 他们的 4×T10 数字【文档：`vLLM-2080Ti-Definitive/profiles/4xT10/README.md`】

| 权重 / 草稿 | KV | 4K/128 prefill / decode | 32K/512 prefill / decode |
|---|---|---|---|
| NVFP4 W4A16 + DFlash2/7 | FP16 | 1435.7 / **220.99** | 1505.4 / 216.84 |
| NVFP4 W4A16 + DFlash2/7 | FP8 | 1334.4 / 213.9 | 1348.4 / 228.8 |
| NVFP4 W4A16 + DFlash2/7 | TQK8V4，C4×220K | 1375.0 / **234.9** | 1380.2 / 154.4 |
| NVFP4 W4A16 + MTP4 | FP16 | 1526.3 / 125.7 | 1517.3 / 123.1 |
| FP8 W8A16 + DFlash2/7 | FP16 | 1433.9 / 191.9 | 1536.1 / 189.4 |
| FP8 W8A16 + MTP4 | FP16 | 1484.3 / 106.0 | 1527.7 / 104.3 |

要点：① prefill 从 4K 到 32K **不掉反升**（`MAX_NUM_BATCHED_TOKENS=2048` 的稳定 chunked 状态）；
② decode 的最大杠杆是 **权重字节（NVFP4 vs FP8 ≈ +110%）与草稿器（DFlash2/7 vs MTP4 ≈ +75%）**；
③ 并发 C4 时 per-request 62.9/65.7 tok/s（2×32K），即聚合 ~128 —— 与 ninfer 的并发水平相当，
**vLLM 也不是并发满分**，这一维是双方共同的空档。

### 4.2 机制清单（含代码路径与 ninfer 落点）

| 机制 | 代码位置 | 为什么 T10 值得 | ninfer 落点 |
|---|---|---|---|
| Turing Marlin：`#if __CUDA_ARCH__ == 750` 整段换 shape（m16n8k16→2×m16n8k8；INT8→4×m8n8k16.satfinite），FP8/FP4/INT4 一套模板 | 上游 `vllm/csrc/quantization/marlin/marlin_mma.h:22,47,104,154,179,236`；内核 `.../marlin/sm75_kernel_float16_{u4,u4b8,fe4m3fn,fe2m1f}_float16.cu`、`sm75_kernel_s8_u4{,b8}_float16.cu` | FP8/NVFP4 checkpoint **在寄存器里解成 FP16 再喂 TC**，不落第二份权重 | 与 `src/ops/common/sm75_mma.cuh` 的 fragment 契约对齐；`ggml_marlin_sm75.cu` 缺的正是这套 |
| Marlin 的前提：repack 权重 + lop3/prmt 解包 + 多 stage smem + per-shape thread config | `vLLM-2080Ti-Definitive/csrc/libtorch_stable/quantization/marlin/{marlin.cuh,dequant.h,marlin_template.h}` | 解释了 ninfer Marlin 原型为什么输给 MMQ（无 repack、单 stage） | 加载期 repack（一次性），或改走 CUTLASS i8816 |
| FP8 checkpoint 在 Turing 上的真实路径（BF16 反量化） | `vllm/model_executor/layers/quantization/fp8.py`（fork 内 443 行附近） | 对照实验必须注明：他们的 "FP8" ≠ FP8 mma | 做同权重对比时写进表 |
| 1-stage vs 2-stage all-reduce，**PCIe 专用门限**："四张 SM75 PCIe，32 KiB 起 2-stage 已经更快" | `vLLM-2080Ti-Definitive/csrc/custom_all_reduce.cuh:295-304` | 与 ninfer 的 `words/whole/scatter` 门限互校；2-stage = reduce-scatter + all-gather，单 rank 流量减半 | `src/core/tensor_parallel.cu` 的 band 表；`--tensor-parallel-transport` 三态 A/B |
| W8A8 的 sm75 CUTLASS C2x dispatch（tile/组合选择） | `.../quantization/w8a8/cutlass/scaled_mm_c2x_sm75_dispatch.cuh` | 与我们已在用的 `cutlass_75_tensorop_i8816gemm_s8_*` 同一族，tile 参考现成 | `cublas_prefill_gate.cpp` 的 tile 选择（128→1024） |
| GDN prefill 后端 `flashqla_legacy`（分块 + 并行 scan） | `vllm/model_executor/.../gdn_prefill_backend`（fork 的 launcher profile 里设） | GDN 是 ninfer prefill 的 15–17% | `src/ops/linear_attention/gated_delta_net/chunked/*` 的 chunk/stripe 标定 |
| 256-dim head + TurboQuant（K8/V4）KV 的长上下文路线 | `profiles/4xT10/qwen27b/w4a16/dflash2-tqk8v4-4x220K-text-only.env`，4×220K 用 923,137 GPU KV tokens | 与 ninfer `d256_profile.h` 的 `rk8v4/k8v4` 等价，可互相验数 | `src/ops/kv_cache/` |
| 混合 TP/PP 拓扑（launcher 支持 TP、PP、TP×PP） | `vLLM-2080Ti-Definitive/launcher.sh` + `profiles/` | 跨桥只有 9.9 GB/s，把 all-reduce 关在 PIX 对内是正交解 | ninfer 目前只有"每卡一 stage"或"全 TP"（`docs/t10-decode-survey.md` §5.2 已列） |

---

## 5. fastllm：它给 T10 的不是多卡并行，而是"重排权重"和"草稿器执行器"

代码：`/public/src/fastllm`。

| 机制 | 代码位置 | 对 T10 的价值 |
|---|---|---|
| **planar 重排**：加载期把量化块拆成平面码/平面 scale，GEMV 顺序读；显式保留原来的 XOR 归约树与 FP16 边界 | `src/devices/cuda/fastllm-gguf-planar.cuh`（"Keep the original XOR16,8,4,2,1 sum tree…"）、`fastllm-gguf-planar-dot.cuh`、`fastllm-gguf-planar.cu` | 这是 **Marlin "无 repack" 问题的第三条解法**：不必上多 stage TC 流水，只要让 decode 的权重读变成连续平面，GEMV 就能贴带宽。与 ninfer "无损优先"的口径兼容 |
| Graph-safe all-reduce：小消息 1-stage peer-read，TP≥4 大消息 reduce-scatter/all-gather；**tagged push**：一个对齐 64-bit store 同时携带 payload 与 sequence tag，省掉独立 peer barrier；固定 graph workspace 以便 warmup 时注册全部指针 | `src/devices/multicuda/fastllm-custom-allreduce.cu:1-8`、`fastllm-custom-allreduce-tagged.cuh:13-18`、阈值 `:67-70`（16 KiB / 1 MiB / TP2 256 KiB） | 与 ninfer 的 `words`（epoch flag）同族；"payload+tag 一个 store" 与 "固定 graph workspace" 两条都能直接用在 T10 的 CUDA-Graph decode 上 |
| 草稿/验证执行器分层：naive draft vs grouped/rankFeatures draft，`CommitRootDraftRows`，5 层 draft（DSpark）；TP 切分的硬规则 "Never split a head's RoPE channels" | `src/devices/multicuda/fastllm-draft-verify.cpp:90`、`fastllm-naive-draft-execution.cpp:176-186` | 那条"别切一个头的 RoPE 通道/共享 KV 头"的规则，正是 ninfer `--tensor-split` 在 4 卡不等份额时最容易踩的坑 |
| paged attention 全家桶（FP8 / FP4-KV 各一版）、KDA/MLA/DSE 混合注意力 | `src/devices/cuda/attention/fastllm-paged-attention-fp{4,8}*.cu` | 说明 4-bit KV 在工程上是常规配置而非实验 |
| `fastkv`（有界状态传输 + 不可变前缀缓存 + 可选 RDMA）与 `fastipc`（共享内存 IPC） | `fastkv/README.md`、`fastipc/` | 若要 host KV 分层或 PD 分离，这是现成组件；T10 上优先级低 |

不适合 T10 的部分：fastllm 的 CUDA 主路是 **SIMT/fp16-dot 优先**（`awq_sm70` 目录里没有 `mma.sync`，
走的是解包 + dot；多卡 draft 的 sm120 系列是 Blackwell 专用），不用 INT8/FP16 张量核做大 GEMM，
也没有 vLLM 级别的连续批处理；它的强项是 CPU/GPU 混合与异构流水。
**抄它的"数据布局与执行器结构"，不抄它的 kernel。**

---

## 6. 1Cat-vLLM 与 ninfer-v100xN：V100 为什么那么快，哪些能搬

### 6.1 先算清"V100 更快"里的成分【推断，来源见括号】

同一负载（2K prompt / 512 out / MTP4 / greedy / committed decode，不含 prefill）：

| 平台 | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| 4×V100-SXM2 16 GB，**NVLink** TP4（`ninfer-v100xN/README.md` v0.2.1） | 312.1 | 436.6 | 702.0 | 1083.4 |
| 2×V100，**PCIe P2P 无 NVLink** TP2（同上） | 220.8 | 297.2 | 436.0 | 603.9 |
| 4×T10 QUASAR W4A8（`docs/performance/tesla-t10-v100xN-quasar-portability-2026-11-15.md`） | **67.7** | — | — | — |

4.61× 的分解：

| 成分 | 值 | 依据 |
|---|---:|---|
| 显存带宽 800 GB/s（HBM2）/ 375 GB/s（GDDR6 实测） | **2.13×** | 【实测1127】 |
| 权重字节（同一 NVFP4 家族，同样 4 卡 TP） | ~1.0× | 两边都是同一 artifact |
| MTP 接受率（72.9% vs 74–76%） | ~1.0× | 【文档】 |
| NVLink vs PCIe（每轮 128 次交换，25 µs vs ~5 µs，轮长 ~9 ms） | **1.06×** | 【实测1115/1127】+ 推断 |
| **剩下的：实现质量** | **≈2.1×** | 推断 |

用带宽线衡量：**V100 侧跑到自己线的 79%，T10 侧只跑到 40%**。
所以答案是："V100 快"= 2.1× 硬件带宽 × 2.1× 软件完成度；**没有任何 V100 独有的魔法**。

另外两个必须写进对照表的差异：V100 侧的 85K 数字是 **220 W / 1200 MHz 或 300 W** 的 SXM2 主机 +
**NVLink + 32 GB**（能放更长 KV），并开启了 `--volta-long-attention` / `--volta-fast-decode`
两个会改变数值关联的实验开关【文档：`ninfer-v100xN/README.md`、`docs/tp4.md`】。

### 6.2 它们真正做了什么（机制 → 代码 → T10 判定）

| 机制 | 代码位置 | T10 判定 |
|---|---|---|
| **QPN**：权重按 N 打包、warp 内 quadpair 沿 N 分工、按 shape 选 split-K、独立 FP32 累加链、不预打包（checkpoint-native） | `1Cat-vLLM/csrc/sm70_turbomind/{qpn_pair_sm70.cuh,ops/fp8_qpn8_sm70.cu,ops/awq_qpn_m1_sm70.cu}`（源自 `dnv2003/v100-skinny`、`haohervchb/sglang-V100`）；`ninfer-v100xN/src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh` | **搬策略，重写指令**：全部是 `m8n8k4`（在 T10 只有 12.7% 吞吐【实测1127】） |
| **打包激活 T9–64**：一次转换服务多个 projection，覆盖 MTP verify / 小并发批的物理区间 | `activation_pack_sm70.cuh`、`nvfp4_volta_batch.cuh`（T9–16 / 17–32 / 33–40 / 41–64 各选物理 warp/K phase） | **最高优先**：ninfer decode profile 里 52% 还在未打包的 A16 kernel（§3.3） |
| E2M1/E4M3 的 shift+rebias 位解码；把 2⁻¹⁴ 折进 group scale；e4m3 掩码必须 `0x3F80` | `ninfer-v100xN/src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh` 头注 | **直接搬**（SM75 既无 FP8/FP4 mma 也无 sm_89 的 `cvt.e4m3x2`，纯位解码是唯一低成本路） |
| **push 式 TP 归约**：本地贡献留寄存器、按全局 rank 顺序 FP32 求和、一次 BF16 舍入；projection→packet→sum/RMSNorm 交接；大 channel（640 KiB）避免小消息退多步 | `ninfer-v100xN/src/ops/kernel/allreduce.cuh:86-183` | **搬机制，重标门限**（NVLink 的 640 KiB 结论在 PIX 12.7 / PHB 9.9 GB/s 上不成立） |
| **packed float push**：把 FP32 partial 重编号指数后压进一个 64-bit atomic，payload+2-bit generation 同字，无需 barrier | `1Cat-vLLM/csrc/sm70_ring_collectives.cu:20-30` | 可试；与 ninfer `words` 的 epoch-flag 等价，但少一次 flag 往返 |
| **prefill 注意力专形内核**：把 6 个 Q 头打包进 GEMM 行维、非因果 prefix + 精确 mask tail、M128/N256/K32 tile、QK epilogue 就地做 softmax（FP32 统计，FP16 概率）、CUTLASS visitor | `1Cat-vLLM/csrc/attention/sm70_v37/{README.md,prefill.cu,gemm_with_softmax.h}` | **形状恰好对得上**：该内核的准入是 **Hq 6 / Hkv 1 / D 256**，正是本模型 TP4 下单 rank 的注意力几何。ninfer 可考虑为 TP4 per-rank 几何做专形（现在走通用几何路由） |
| **GDN verify 专形内核**：packed `[T, q|k|v]` 行、按 token 的 state slot、FP32 state 原地更新；CTA 先把 T 步的 QK L2 归一/门控/V 切片算进 smem，让串行递推不等 HBM | `1Cat-vLLM/csrc/sm70_turbomind/ops/gdn_verify_sm70.cu:1-13`（KD 128, TMAX 8） | **直接对症 §3.4 的 per-lane 3.8 ms**：MTP verify 的 GDN 成本就是串行递推 |
| DFlash2 drafter 专形 GEMM（FP16 权重、独立 K 分区 FP32 累加） | `.../ops/dflash2_fp16_m8_sm70.cu:1-6` | 与 ninfer 的 `--spec dflash2`（未测）配套 |
| prefill/decode 交错 + admission 计费（PR#3，90 文件，未碰 `src/ops`） | `ninfer-v100xN`（文档）；ninfer-t10 已有 `--decode-rounds-per-prefill` | **值得参考**，但 §2.3 说明更大的边际在 per-lane 成本 |
| 1Cat 的 SM70 专属开关 **481 个**（`vllm/envs.py` 里 `VLLM_SM70_*`：GDN 22、AWQ_MOE 18、FP8_MOE 15、QWEN_GDN 12、NVFP4_QWEN38 12、AWQ_MLP 12、DFLASH2_FUSED 8、TP4_PUSH 7、FLASH_V100 6、MTP_DYNAMIC 6…） | `1Cat-vLLM/vllm/envs.py` | 说明"V100 很快"是数千次 shape 级 A/B 的结果；ninfer 的 device-profile 路线是同一种方法论，**继续用它，不要引入 env-flag 泥潭** |

### 6.3 判定：什么不能搬（硬证据）

| 不能搬 | 证据 |
|---|---|
| `m8n8k4` / WMMA fragment 与 tile 常量 | 【实测1127】11.30 vs 89.09 TFLOP/s（12.7%），且 sm_75 上**能编译**→ 静默劣化 |
| V100 的 occupancy 假设（2048 线程/SM） | T10 = **1024 线程/SM**【实测1127】→ 任何 tile/warp 数都要重算 |
| NVLink 的 packet 门限与"四卡全连接" | 本机 PIX 12.7 / PHB 9.9 GB/s，两档【实测1127】 |
| "sm80 代码改个 arch 号就行" | `cp.async`、`m16n8k16`、`m16n8k32`、`.tf32` mma、`mbarrier`、`redux.sync.f32`、`stmatrix` 在 sm_75 编译期就失败（`docs/t10-decode-survey.md` §3 的逐条 ptxas 实测） |
| V100 的绝对吞吐数字 | 32 GB / NVLink / 220–300 W / FP8-KV / 实验数值开关，全都不可迁移 |

---

## 7. 行动清单（按"预期收益 ÷ 成本"排序）

| # | 动作 | 依据与预期 | 入口 | 验收 |
|---|---|---|---|---|
| **A1** | **补一份 q4lynn MTP3 decode 的 Nsight**（本机唯一缺的关键证据） | 现在 decode 只能反推；没有 per-kernel GB/s 就无法判断 §2.3 的 55% 是内核还是交换 | `--spec mtp --draft-tokens 3`，单请求，`nsys profile --cuda-graph-trace=node` | 每个 GEMV 记 实测 GB/s；每个 TP 交换记 实测 µs |
| **A2** | **把整数 A8 的 token tile 从 128 抬到 ≥1024（或对 N 切块复用权重）** | M=128 时 50–57 TF/s & 53–57% 带宽；M≥1024: 111–118 TF/s【实测1127】 → prefill 潜在 **+30～60%**（受覆盖率折减） | `src/ops/linear_swiglu/q4cublas/cublas_prefill_gate.cpp:16`、`cublas_prefill_first_width()`；`src/ops/linear/part_projection.cpp` | 固定 NIAH + 8K/64K/141K 两点两轮交错；显存峰值不升 |
| **A3** | **测 `--spec dflash2`（含 DFlash2 artifact）与 MTP3/MTP4 同 fixture 三方对比** | vLLM 同机 DFlash2/7 decode 190–235 vs MTP4 104–126【文档】；ninfer T10 从未测过 | `--spec dflash2`、`configs/qwen3.8-27b-dflash2.ini`、`src/models/dflash2/`、`src/models/qwen3_5/execution/draft.cpp:718-910` | 完整轮次 + 输出质量（GPQA/固定 NIAH），不接受只看 tok/s |
| **A4** | **decode 单算子级调度**（不是再搬打包布局）：以 A1 的 profile 为准，对生产 q4lynn 的每类投影做寄存器/指令调度与解包路径重写；QPN 布局实验已到收益边界 | §3.3：A16 占 52%；QPN 三轮停在 60.5 vs 67.6【文档】；V100 侧 2.1× 软件差主要来自这里 | `src/ops/linear/nvfp4/{nvfp4_a16_mma.cuh,nvfp4_a16_sliced_k_mma.cuh,nvfp4_turing_qpn.cu}`、`src/ops/linear/q4/*`、`src/ops/common/sm75_mma.cuh` | 先单算子 oracle（对 `tools/w4a8_*_probe.cu`、`t2_a8_tile_probe.cu`），只对实测胜出的 shape 开 gate |
| **A5** | **份额与 rank0 残余**：先让 capacity 日志输出"每 rank 每 token 字节"，再扫 `--tensor-split` | rank0 5.78 vs 4.47 GiB → 上限 74.6 → 60；均衡后回到 74.6 | `src/core/tensor_split.{h,cpp}`、`src/models/divided_head.cpp`、capacity 报告（`src/serve/load_report.cpp`） | C1 与 C2+Graph 都测（README 已警告 uneven split 与 CUDA Graph 的 GGUF shape 冲突） |
| **A6** | **并发边际成本 8.9/4.8/2.0 ms → 目标 ≤0.5 ms**：跨 lane 批处理 GDN verify / small-T attention / 采样 | §2.3 阶梯；C8 聚合 169 vs 摊权重线 ~296（57%） | `recurrent.cuh`、`causal_cache/int8/small_t*.cuh`、`src/models/qwen3_5/program/decode.cpp:700,922`（lanes 批处理入口） | C1/C2/C4/C8 矩阵 + 图命中确认；MTP3 的 C2>C4 关系是否改变 |
| **A7** | **GEMM epilogue 融合**：`store_fp32_epilogue`(5.3%) + `quantise_tokens_to_int8`(3.9%) + 权重反量化(3.4%) 合进 CUTLASS/交换 kernel | 纯搬数，风险低 | `src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.cu`、`src/core/tensor_parallel.cu` 的 reduce kernel | 求和顺序变化必须声明（非无损）+ ppl 复核 |
| **A8** | **GGUF 加载期重排**（平面码/平面 scale，N-major + 16 B 对齐）二选一：喂 MMQ-CUTLASS 混合路，或喂 Marlin-like | 解释 Marlin 原型 595 vs MMQ 912 的差距；fastllm 的 planar 是无损先例 | `src/ops/linear/gguf/ggml_bridge*.h/cpp`、`ggml_marlin_sm75.cu`、参考 `fastllm-gguf-planar.cuh` | FP64 oracle + guard bytes + 加载时间与每卡显存增量必须报 |
| **A9** | **通信门限本机重标 + 与 sum/RMSNorm 融合**（把 128 次交换的 2.6–3.8 ms/轮压掉一半） | 交换 = decode 的 8–14%；PIX/PHB 差 28%；vLLM 2-stage 门限 32 KiB | `src/core/tensor_parallel.cu`（band 表 1725-1785）、`--tensor-parallel-transport` | 用 `tools/tp_exchange_bench.cu` + 启动自测表交叉核对，≥3 个尺寸更优才改 |
| **A10** | **路由标定稳定性**：把 11 个抖动 key 的候选实测差写成固定表，并给 CI 一个"两次标定一致才算数"的检查 | §3.5 | `src/calibration/route_catalog.cpp`、`src/runtime/engine/device_profile.cpp:287-292` | 两次 `ninfer-calibrate` diff 为空 |

**不建议做**：把 1Cat/v100xN 的 tile 常量或 `m8n8k4` 直接搬下来（§6.3）；
把 Marlin 当单内核而非前提（§0.8）；拿不同 artifact / KV 精度 / 草稿器之间互相换算；
只测算子不测整轮 committed wall。

---

## 8. 复现

```bash
# 设备/带宽/张量核/P2P/TP 交换（本轮输出在 profiles/probe-20261127/{hw_bw,hw_tc,hw_ex}.log）
cd /public/src/ninfer-t10/profiles/probe-20261115
nvcc -O3 -arch=sm_75 t10_probe2.cu -o /tmp/t10_probe2 && nvcc -O3 -arch=sm_75 tc_probe.cu -o /tmp/tc_probe
/tmp/t10_probe2 bw ; /tmp/tc_probe all ; /tmp/t10_probe2 exchange

# cuBLASLt 可达算力：NN（cublas_nn.log）vs TN（cublas_tn.log / cublas_tn_tiles.log）
cd /public/src/ninfer-t10/profiles/probe-20261127
nvcc -O3 -arch=sm_75 cublas_gemm_probe.cu     -o /tmp/g_nn -lcublasLt && /tmp/g_nn 0     # NN
nvcc -O3 -arch=sm_75 cublas_gemm_probe_tn.cu  -o /tmp/g_tn -lcublasLt && /tmp/g_tn 0     # TN
# 注意：A 必须是 N×K 的 col-major 且 TRANSA=T（TN），否则 sm75 的 s8 只有 17 TF/s。
# 注意：本机 GPU0 常驻 12 GB（服务在线），大 shape 会 cudaMalloc 失败 → 跑 decode/小 shape 时忽略 err 2。

# 在线服务口径（数字来自服务端 --request-log-jsonl）
#   computed_prefill_tokens / prefill_s ；(completion_tokens-1) / decode_s ；speculative.*
python3 /tmp/bench3.py          # 该脚本副本在 profiles/probe-20261127/
tail -f /public/llm/qwen3.8-27b-ninfer.jsonl | grep request_done

# 建议补的那一次 decode Nsight
build/apps/ninfer-serve /public/llm/models/qwen/ninfer-qwen3.8-27b/qwen3.8-27b-coder390-q4lynnstyle-q8mtp.ninfer \
  --devices 0,1,2,3 --tensor-parallel --tensor-parallel-prompt-partials int8 \
  --prefill-cublas --prefill-chunk 4096 --embedding-residency host \
  --max-context 66560 --kv-capacity auto --kv-dtype int8 --max-concurrency 1 \
  --spec mtp --draft-tokens 3 --adaptive-mtp --ngram-draft-tokens 0 --mtp-attention-window 4096
```

关键日志与记录：

| 内容 | 路径 |
|---|---|
| 本轮探针与原始日志 | `ninfer-t10/profiles/probe-20261127/`（`hw_bw.log`、`hw_tc.log`、`hw_ex.log`、`cublas_{nn,tn,tn_tiles}.log`） |
| 2026-11-15 指令边界/带宽/交换探针 | `ninfer-t10/profiles/probe-20261115/`（`asm_probe.cu`、`genasm.py`、`smi.log`） |
| q4lynn prefill kernel mix | `ninfer-t10/profiles/bench/t10-optimization/nsys/q4lynn-kernels.txt` |
| row-split Q4/Q5 + BF16 store mix | `ninfer-t10/profiles/bench/t10-fp8-convert/q4q5-bf16store-kernels_cuda_gpu_kern_sum.csv` |
| QUASAR W4A8 decode mix | `ninfer-t10/profiles/bench/t10-quasar/quasar-w4a8-mtp4-2k-kernels_cuda_gpu_kern_sum.csv` |
| 当前生产数字（合并后） | `ninfer-t10/docs/performance/tesla-t10-upstream-merge-2026-11-27.md` |
| 并发矩阵 | `ninfer-t10/docs/performance/tesla-t10-mtp-concurrency-2026-11-15.md` |
| 同机 vLLM 基线 | `vLLM-2080Ti-Definitive/profiles/4xT10/README.md`（含测试环境与 GPU 选择说明） |
| V100 侧口径与数字 | `ninfer-v100xN/README.md`、`docs/tp4.md`、`docs/v100-decode-survey.md`、`docs/v100-implementation.md` |

术语：**prefill / plain decode / MTP decode / committed wall / 聚合并发** 四个口径永不互加；
MTP 数字必须同时报接受率与 token/轮。

---

## 9. 未测 / 不确定

- 没有 q4lynn decode（尤其 MTP3 verify）的 kernel 级 profile；§2.3 的 F/M 分解是从吞吐反推的模型，
  A1 之前只当假设用。
- 没有测 `--spec dflash2`、`--spec dspine`、INT8/BF16 partials 的 perplexity 影响（文档同样标注未跑）。
- cuBLASLt TN 的 INT8 数字（113–118 TF/s）是在**全 1 数据**上测的；实际权重/激活的
  scale 路径（token int8 量化、channel absmax）会把一部分 epilogue 成本加回来，
  所以 §2.2 的 8,560 tok/s 是"上界的上界"。
- 交换探针的重复轮次抖动约 2×（1 KiB 15.9→19.3 µs、256 KiB 181.7→321.7 µs），
  任何 <30% 的通信改动都要 ≥3 尺寸 × 两轮交错才能定论。
- 外部来源（`1Cat-vLLM`、`ninfer-v100xN`、`fastllm`、`vLLM-2080Ti-Definitive`）只读代码与本仓库文档，
  未在本机重跑它们的服务；跨仓库比较都注明了 artifact / KV 精度 / 草稿器 / 功耗差异。
- 视觉路径、MoE 家族、`qwen3_8_flash_next`、PTQ1_0 三元 Bonsai 2.5 在 SM75 上都没有可用路线或实测
  （`docs/performance/tesla-t10-upstream-merge-2026-11-27.md` "What the batch brings"）。
