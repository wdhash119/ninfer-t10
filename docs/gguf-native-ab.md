# Qwen4Exp 原生 GGUF / NInfer 对照实测

本页记录 2026-12-13 的一次本机顺序 A/B。它回答容器直读与同源 NInfer v3 的实际启动、运行和输出差异；
权重文件操作见 [权重与相关文件使用指南](weight-files.md)。

## 配置与方法

- 4× Tesla T10（sm_75），pipeline `--devices 0,1,2,3`，每路 `--max-context 8192`。
- text：同一 UD-Q4_K_XL release；完整产品另含 F16 mmproj（两侧均转 BF16 计算）、Q8_0 MTP 和
  **同一张 Q8_0 PLE**。
- NInfer 基线使用同源 **v3** 组件，避免把 v4 压缩、prepacked views 或 I/O hints 误算成容器差异。
- 所有进程顺序启动和退出，没有并行 GPU 工作。每项先 warm-up，再以 greedy、thinking off、
  64 output tokens 测量。
- 原生 cold/warm 指 sidecar 首次建立与后续命中；sidecar 命中仍需读取源对象来建立内容身份，
  不是“零源文件 I/O”。

## 启动与运行

| 场景 | 原生 GGUF | NInfer v3 |
|---|---:|---:|
| text-only，cold sidecar | 16.6 s | 20.6 s |
| text-only，warm sidecar | 15.9 s | 同上，20.6 s |
| 完整产品，使用 manifest 的 PLE SHA-256 | 17.2 s | 21.9 s |
| text-only prefill | 282.8 token/s | 282.5 token/s |
| text-only decode，无 MTP | 68.4 token/s | 67.9 token/s |
| 完整产品 prefill | 284.7 token/s | 288.2 token/s |
| 完整产品 decode，MTP2 | 104.0 token/s | 107.9 token/s |

这些是本机单次实测，不是跨机器性能承诺。完整产品两边的显存总量约为 26.8 GiB 与 26.3 GiB；
请求调度和 MTP 接受数会影响单次 decode 数字。

最初的原型即便已有 bundle 清单，仍为外部 Q8 PLE 重新读取 21.5 GB 并计算 SHA-256，完整原生启动为
148.9 s。改为使用清单已记录的 SHA-256 后降到上述 17.2 s；`NINFER_VERIFY_CHECKSUMS=1` 仍可在加载时
校验 manifest 的 XXH3 和文件大小。摘要属于离线产品记录，不应在每次启动重复计算。

## 输出与数值一致性

- 确定性短文本 `Answer with exactly: hello`：两侧均回答 `hello`。
- 同一张纯红 PNG：两侧均回答 `red`，图像请求均为 100 prompt tokens。
- 原生 Vision 的 **441 个逻辑参数全部与转换后的 NInfer Vision overlay 逐字节一致**。
- 64-token 长文本在这段实测中**不是逐 token 相同**，不能写成“输出完全一致”。

最后一项有明确的已知精度来源：转换器的 `hc_matrix_source` 将 hyper-connection 矩阵统一写成
Q8_0，而原生 GGUF 计划保留 release 中这些矩阵已有的 ggml block 类型。整体 release 名称相同并不等于
每个内部矩阵具有相同量化字节。因此本对照证明的是可启动、可生成、Vision 值一致和相同功能路径，
不是跨两种 HC 精度策略的 logits/文本逐位等价。需要这种等价时，应先统一 HC 精度策略，再比较 logits。

完整产品还验证了独立 MTP 不会因对象名相同而误用主模型的 Q5_K blk.40：它的 Q8_0 权重在合并时保留于
独立命名空间；只有显式声明的 embedding/output/table 才共享。

## 回归入口

真实 release 测试由环境变量控制，普通测试不会意外读取大模型：

- `ninfer_qwen4_exp_gguf_native_test`：原生 config/frontend；
- `ninfer_qwen4_exp_gguf_plan_test`：真实 text plan；
- `ninfer_qwen4_exp_gguf_components_test`：text、MTP、PLE、Vision 及独立对象合并；
- `ninfer_qwen4_exp_gguf_vision_compare_test`：441 个 Vision 参数的 Binding 字节对照；
- `ninfer_artifact_derived_test`、`ninfer_artifact_gguf_reader_test`、
  `ninfer_artifact_gguf_bundle_test`：轻量边界、原子性与 resolver 回归。
