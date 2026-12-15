# 权重与相关文件使用指南

本文说明如何正确打开、配套、移动和校验 GGUF、NInfer sidecar、v3/v4 `.ninfer`、分片文件和
`.ninfer-bundle`。它面向日常使用；二进制目录、对象编码和 writer 规则见
[Artifact container](maintainer/artifact-container.md)，转换 recipe 见
[Weight conversion](weight-conversion.md)，GGUF 数值格式见 [GGUF block formats](gguf.md)，原生 GGUF 与
NInfer 的实测及输出等价边界见 [Native GGUF A/B](gguf-native-ab.md)。

以下命令以 `ninfer-serve` 为例，省略设备、KV cache、sampling 等与文件格式无关的选项。
所有路径都可用绝对路径；相对路径按启动进程时的当前目录解释。

## 1. 先确认打开的是什么

| 文件/目录 | 应该交给程序的入口 | 还需要的文件 | 能否单独作为完整模型 |
|---|---|---|---|
| 单文件 GGUF | `model.gguf` | 同目录无额外要求；Qwen3.5 可选 HF override | 受支持的 Qwen3.5/Qwen4Exp text release 可原生直读 |
| GGUF 分片集合 | `NAME-00001-of-0000N.gguf` | 同目录其余 shard | 同上；缺所需 shard 不是完整模型 |
| `.gguf-bundle` | `model.gguf-bundle` 清单 | 清单引用的 text/Vision/MTP/PLE 全部 GGUF/shard | 可以；原生多组件、免 HF checkpoint |
| Sidecar `.nids` | **不要直接打开**；用 `--sidecar DIR` 指定其所在目录 | 原 GGUF/`.gguf-bundle` | 不能；它只是派生权重缓存 |
| v3 `.ninfer` | 入口 `model.ninfer` | 若目录声明续卷，入口旁需要全部所需 `.part-*` | 可以，已包含 config、bindings、Uses 和前端资源 |
| v4 `.ninfer` | 入口 `model.ninfer` | 同 v3 | 可以；还可能带压缩、derived views 和 I/O hints |
| `.ninfer-bundle` | `model.ninfer-bundle` 清单 | 清单引用的所有组件及组件自己的续卷 | 可以；**清单本身不是权重文件** |

最重要的规则是：**GGUF 打开第一片，NInfer 打开入口，bundle 打开清单，sidecar 只指定目录。**

### 版本号并不互相等同

- GGUF v2/v3：GGUF 自己的容器记录版本；当前 GGUF Reader 两者都接受。
- NInfer v3/v4：`.ninfer` 的 artifact 容器版本，由 magic 判断，不由量化名称或文件大小判断。
- `nids:v2`：当前 sidecar **缓存键文本**版本；`.nids` 文件头格式版本仍是 1。
- `ninfer-bundle-v1` / `gguf-bundle-v1`：两套产品清单版本，与 GGUF/NInfer 容器版本无关。
- Q4_K、Q8_0、IQ4_XS、NVFP4 等是权重数值/量化格式，不是上述容器版本。

## 2. GGUF：原生 text 直读，完整产品使用 `.gguf-bundle`

### 2.1 当前原生范围

当前原生路径支持受版本的 **Qwen3.5 Dense/MoE** 与 **Qwen4Exp MoE** text release。加载器直接
读取 GGUF metadata，构造严格校验后的内部 config、tokenizer、chat template、generation config
和逻辑参数计划；完整 metadata release 不需要 HF checkpoint，也不需要临时资源文件。

```bash
./build/apps/ninfer-serve /models/qwen-gguf/model.gguf
```

关键数学字段缺失或互相矛盾时会明确指出 metadata key，而不是猜测另一种模型。Qwen3.5 仍可用
`--gguf-hf-dir DIR` 显式选择匹配 checkpoint 的 config/frontend 适配路径；该目录必须属于同一份
权重。Qwen4Exp 当前原生计划以其自身 `qwen4exp.*` metadata 为准。

直接打开一个 GGUF 只描述该 release 的组件。Qwen4Exp 主文件可以内嵌 MTP 权重或 PLE 表，但独立
Vision/MTP/PLE GGUF 不会因为“放在同一目录”就自动组成产品；应使用第 9 节的 `.gguf-bundle`。
DFlash2、DSpine、loop adapter 等尚未提供原生 GGUF 计划的组件仍按对应 recipe 转换为 `.ninfer`。

### 2.2 派生权重与运行边界

不使用 sidecar 时，每次启动都重新计算 GGUF 没有按模型读取形式存储的派生权重，例如中心化
norm、`log(-x)`、卷积/head 重排、row/column gather、Vision F16→BF16 和 vocabulary padding。

直读 GGUF/`.gguf-bundle` 还有两项边界：

- 不接受把另一个 GGUF 当 NInfer overlay；每个组件必须有自己的计划。
- 无清单摘要的内嵌/外部 PLE 会以 64 MiB 窗口流式计算对象 SHA-256，不做整表宿主分配；这仍然
  需要一次完整表 I/O，需要快速重复启动时推荐用 `.gguf-bundle` 记录摘要。
- 不接受 `--disk-kv-path` 的持久 disk KV tier。结构 artifact id 不足以防止同构模型恢复彼此的
  KV/draft state。请转换为内容身份的 `.ninfer`，或去掉该选项；进程内 Device/Host cache 不受影响。

Sidecar 与 disk KV 是两种完全不同的文件：**sidecar 保存派生权重，disk KV 保存运行时状态。**

## 3. GGUF 分片：打开第一片，保持整组文件名和序号

典型集合：

```text
model-00001-of-00003.gguf
model-00002-of-00003.gguf
model-00003-of-00003.gguf
```

正确命令仍然只指定第一片：

```bash
./build/apps/ninfer-serve /models/model-00001-of-00003.gguf \
  --sidecar /var/cache/ninfer/qwen-derived
```

Reader 会在第一片所在目录寻找同 basename、同总数的后续 shard，并检查已声明的：

- `split.no`：从 0 开始，必须等于该 shard 的实际序号减 1；
- `split.count`：必须与文件名中的总分片数一致；
- `split.tensors.count`：完整集合时必须等于实际 tensor 总数；
- 各 shard 的 `general.alignment` 必须一致。

注意：

- 不要打开 `00002` 或 `00003`。
- 不要把不同模型、不同量化或不同拆分批次的 shard 混在同一 basename 下。
- 不要只改后续文件名而不改序号；最简单可靠的做法是保留 exporter 的原始命名。
- 移动时整组一起移动，保持 basename、`NNNNN-of-NNNNN` 和相对位置不变。
- 缺少后续 shard 时，catalogue 可以记录缺片，但模型 plan 会在需要其中的 tensor 时失败；
  对正常 serving 应始终分发完整集合。

某些离线转换 recipe 允许最后一片来自另一个来源（例如独立的 n-gram table），那是该 recipe
的明确规则，不代表直读 GGUF 可以自动推断缺片内容。

## 4. Sidecar `.nids`：派生权重缓存，不是第二种模型格式

### 4.1 启用方式

```bash
./build/apps/ninfer-serve /models/model.gguf \
  --sidecar /var/cache/ninfer/qwen-derived \
  --sidecar-mode auto
```

目录中大致会看到：

```text
qwen-derived/
  blk.0.attn_norm.weight-norm-centre-<key-hash>.nids
  blk.0.ssm_a-log-negate-<key-hash>.nids
  ...
```

一个 `.nids` 文件只保存一个派生对象。payload 从 4096 字节开始，使命中对象可以作为入口的一
个独立文件按偏移读取。原始 GGUF 及可选 HF checkpoint 不会被 sidecar 替代，也不会被写入。

Sidecar 不保存：

- 原本就可直接读取的 GGUF tensor；
- tokenizer、chat template 或 generation config；
- KV cache、prompt prefix、sampling state；
- 原本就可直接读取的完整 Vision/MTP 组件或 NInfer overlay。

text、Vision 和 MTP 各自计划中**计算出来**的对象可以缓存；sidecar 不是这些组件权重文件的替代品。

### 4.2 四种模式

| 模式 | 命中时 | 未命中时 | 写文件 | 适用场景 |
|---|---|---|---|---|
| `off` | 不查询 | 重新计算 | 否 | 禁用缓存、验证无缓存结果 |
| `auto`（默认） | 读取缓存 | 重新计算 | 是 | 日常重复使用同一 release |
| `readonly` | 读取缓存 | 重新计算 | 否 | 共享只读缓存、禁止当前进程改动 |
| `refresh` | 仍然重新计算并比较 | 重新计算 | 是，按需修复/重写 | 审计缓存、升级转换语义、修复陈旧或损坏条目 |

`--sidecar-mode off` 即使没有删除旧目录，也不会查询或写入它。若想完全不用缓存，通常只需
不指定 `--sidecar`。

### 4.3 为什么换模型后不能直接复用旧缓存

GGUF artifact id 是结构身份：architecture、tensor 数和 shard 长度，不包含全部权重内容。
两个同构微调模型可能拥有相同 id。当前 `nids:v2` 因此采用：

- entry id、source id、transform 和产出对象的 format/layout/shape/bytes；
- 对所有读取源值的 transform，额外加入源对象的 XXH3-64 内容摘要；
- `TiledColumns` 只由形状和 head widths 决定，使用 `source-shape-only`，不读取大矩阵；
- Vision `Concatenate` 还记录第二来源 id/XXH3 和 temporal interleave 宽度，防止混用另一组切片。

结果是：

- 同一 release 改名，权重不变，仍可命中；
- 同布局但源权重不同的 release，变化的派生对象不会误用旧缓存；
- 内容相同的未变化对象仍可以命中；
- `nids:v1` 文件不会被 v2 查询到，可在确认没有旧版本使用后自行清理。

### 4.4 性能与完整性预期

- miss 时，源对象只读取一次，同一份字节用于哈希和派生计算。
- hit 时，也必须先读取并哈希源对象，才能证明缓存属于它；sidecar **不是零源文件 I/O**。
- `PadRows` 的源表可能很大，评估暖启动收益时应把这部分读取和磁盘占用算进去。
- `auto`/`readonly` 不会重新哈希缓存 payload。不可信缓存请先使用 `refresh`，并可在启动时设置
  `NINFER_VERIFY_CHECKSUMS=1` 让 materialization 路径执行对象校验。
- `refresh` 会重新计算，因此能发现“payload 和 header hash 被一起改掉”的自洽陈旧条目，并修复它。
- 缓存写失败通常不会阻止本次加载；本次仍使用重新计算的结果，并在 sidecar stats 中记录失败。
- 临时 `.tmp*` 文件可能是异常退出留下的写入残留，确认无写入进程后可清理；不要删除正在
  使用的整个模型目录来代替 `refresh`。

## 5. v3 `.ninfer`：自包含语义的默认 artifact

v3 artifact 已携带模型 config、对象、逻辑 bindings、Uses、文件目录和前端资源，不需要
`--gguf-hf-dir` 或 sidecar：

```bash
./build/apps/ninfer-serve /artifacts/model.ninfer
```

典型转换形式：

```bash
python3 -m tools.convert \
  --model /models/qwen-hf \
  --recipe RECIPE \
  --source gguf=/models/model-00001-of-00003.gguf \
  --out /artifacts/model.ninfer
```

`RECIPE` 必须按模型选择，不能用 GGUF 直读支持范围去推断所有 recipe。转换时前端资源也会写入
artifact；之后 serving 不再依赖原 HF 目录。

v3 的关键特征：

- 入口和续卷 magic 都是 v3；
- JSON directory 描述全部对象和文件；
- 默认 4096 字节 payload 对齐；
- 默认只生成一个文件，只有显式 `--max-file-bytes` 才拆分；
- v2 artifact 不被当前 Reader 接受，需使用
  `tools/upgrade_ninfer_v2_to_v3.py` 升级，而不是改扩展名。

## 6. v4 `.ninfer`：同语义入口，更多可选存储优化

v4 也以 `.ninfer` 为入口，使用方式与 v3 相同：

```bash
./build/apps/ninfer-serve /artifacts/model-v4.ninfer
```

v4 可按生成配置携带：

- Zstd 压缩 directory；
- 2 MiB hugepage payload 对齐；
- `binding_banks` / `use_banks` 的紧凑目录表示；
- 对象 XXH3-64 和分块校验；
- seekable Zstd/LZ4 对象压缩；
- 面向特定目标架构的 prepacked derived views；
- direct I/O、io_uring、GDS 等 `io_hint`。

这些是**可选能力，不是每个 v4 文件都必然全部具备**。v4 不意味着可以直接套用到所有 GPU；
derived view 应由 Reader 按目标架构选择，转换时也应保留模型所需的回退对象。

不要把 v3 文件改名为 v4，也不要用普通 v3 converter 的参数想象一个 `--v4` 开关。v4 由对应
v4 writer/专用转换流程生成；组件版本由 magic 和 directory 决定。

## 7. `.part-NNNN`：NInfer 续卷，不是独立模型，也不是 GGUF shard

如果转换时显式给出大小上限：

```bash
python3 -m tools.convert \
  --model /models/qwen-hf \
  --recipe RECIPE \
  --source gguf=/models/model.gguf \
  --max-file-bytes 4000000000 \
  --out /artifacts/model.ninfer
```

可能得到：

```text
model.ninfer
model.ninfer.part-0001
model.ninfer.part-0002
```

启动时只打开入口：

```bash
./build/apps/ninfer-serve /artifacts/model.ninfer
```

规则：

- 不要直接打开 `.part-0001`；它没有完整的模型语义入口。
- 续卷属于入口 `files` 表记录的集合，Reader 会检查 magic、part index、artifact id 和实际长度。
- v3 与 v4 的续卷 header 不同，不能混用。
- 对象可以跨续卷边界；这不等于权重被改成另一种格式。
- 移动时保持入口和续卷在同一目录、文件名不变。目录整体移动可以，单独移动一个续卷不行。
- 下载/分发时可以只延迟获取尚未用到的续卷，但读取到相关对象时它必须存在；完整模型分发
  应包含目录声明的全部文件。

`.part-NNNN` 与 GGUF 的 `0000N-of-0000N` 是两套独立分片协议，不能相互改名或混用。

## 8. `.ninfer-bundle`：把多个 artifact 组件组成一个可分发产品

### 8.1 清单与组件

典型目录：

```text
dist/
  Qwen4-35B-A3B-unc.ninfer-bundle
  Qwen4-35B-A3B-unc-text-UD-Q4_K_XL.ninfer
  Qwen4-35B-A3B-unc-vision-FP16.ninfer
  Qwen4-35B-A3B-unc-mtp-Q8_0.ninfer
```

清单是 JSON，版本为 `ninfer-bundle-v1`。`text` 是必需的 base component；`vision`、`draft`、
`mtp`、`loop` 等作为 overlay 按确定顺序附加，`ple` 可提供独立 n-gram table。

正确启动：

```bash
./build/apps/ninfer-serve /dist/Qwen4-35B-A3B-unc.ninfer-bundle
```

不要只打开其中某个组件文件后认为加载了完整 bundle：那样可能丢失 Vision、draft、loop 或 PLE
等组件。

### 8.2 可读文件名、内容记录和移动

`create_bundle` 把每个组件写成 `<模型名>-<role>[-<精度标签>]<源文件扩展名>`，默认放在清单同一
目录；显式 `blobs_dir` 时放入该目录，文件名规则相同：

```python
from pathlib import Path
from tools.artifact.bundle import create_bundle

create_bundle(
    Path("/dist/Qwen4-35B-A3B-unc.ninfer-bundle"),
    {
        "text": Path("/artifacts/model-text.ninfer"),
        "vision": Path("/artifacts/model-vision.ninfer"),
        "mtp": Path("/artifacts/model-mtp.ninfer"),
    },
    name="Qwen4-35B-A3B-unc",
    labels={"text": "UD-Q4_K_XL", "vision": "FP16", "mtp": "Q8_0"},
)
```

- 扩展名取源文件自己的后缀，没有后缀的源文件用 `.ninfer`；`name`、role、label 里不要写扩展名。
- 不传 `labels`（或某个 role 没有标签）时省略该段，得到 `Qwen4-35B-A3B-unc-mtp.ninfer` 这种名字。
- `name`、role、label 会保留大小写、下划线、点号和连字符，但不能为空、不能是 `.`/`..`、不能含
  路径分隔符、NUL 或控制字符，两个 role 也不会得到同一个文件名（用 label 区分）。
- 每个组件的 SHA-256、XXH3 和字节数照旧完整写入清单；加载和校验只按清单里的路径与哈希，不看
  文件名，所以旧清单（含 `blobs/sha256/<sha256>.ninfer` 的布局）继续可读，旧文件不需要迁移。
- 相同内容的不同 role 各有自己的可读文件名，字节用 hard link 复用（跨文件系统等情况退化为复制），
  清单里 `sha256` 一致。`move_blobs=True` 只在内容已经落盘后才移除源文件，且不会移除本身还是
  bundle 目标的路径。
- 目标文件名已被其他内容占用时直接报错，不会静默覆盖；清单本身始终原子替换。

移动或复制 bundle 时：

- 同时带上清单和全部组件文件；
- 保持清单中相对路径有效，通常就是保持整个 `dist/` 树；
- 不要只复制 manifest；
- 每个组件若自身还有续卷，也必须保证其 `files` 表所需文件一并存在且可解析。标准
  `create_bundle` 的输入以单文件组件最省心。

### 8.3 校验行为

- 清单声明 `bytes` 时，加载会核对组件实际大小。
- Engine 在 `NINFER_VERIFY_CHECKSUMS=1` 时校验组件 XXH3；materialization 的对象校验也由该开关启用。
- `tools.artifact.inspect --verify` 会校验 manifest 的 SHA-256/XXH3，并继续校验组件 artifact 内
  带校验和的对象。
- 校验会增加启动 I/O；首次下载、迁移或怀疑损坏时启用最有价值，不能把它理解为零成本常驻检查。

## 9. `.gguf-bundle`：免 HF 的原生完整产品

`gguf-bundle-v1` 把分别拥有原生计划的 GGUF 组件组成一个产品。它不是 NInfer overlay 清单，
也不会把第二个 GGUF 覆盖到 base Reader。每个 role 都记录可读文件名、全部有序 shard 以及每片
SHA-256、XXH3 和 bytes：

```text
dist/
  Qwen4-35B-A3B-unc.gguf-bundle
  Qwen4-35B-A3B-unc-text-UD-Q4_K_XL-00001-of-00002.gguf
  Qwen4-35B-A3B-unc-text-UD-Q4_K_XL-00002-of-00002.gguf
  Qwen4-35B-A3B-unc-vision-FP16.gguf
  Qwen4-35B-A3B-unc-mtp-Q8_0.gguf
  Qwen4-35B-A3B-unc-ple-Q8_0.gguf
```

在仓库根目录构建：

```python
from pathlib import Path
from tools.artifact.bundle import create_gguf_bundle

create_gguf_bundle(
    Path("/dist/Qwen4-35B-A3B-unc.gguf-bundle"),
    {
        "text": Path("/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        "vision": Path("/gguf/mmproj-F16.gguf"),
        "mtp": Path("/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf"),
        "ple": Path("/gguf/Qwen4-35B-A3B-engram-Q8_0.gguf"),
    },
    name="Qwen4-35B-A3B-unc",
    labels={"text": "UD-Q4_K_XL", "vision": "FP16", "mtp": "Q8_0", "ple": "Q8_0"},
)
```

- 当前 Engine 的多组件装配面向 **Qwen4Exp MoE**；Qwen3.5 请直接打开其 text GGUF，或转换为
  `.ninfer`/`.ninfer-bundle`。
- `text` 必需；`vision`、`mtp`/`draft`、`ple`/`ngram` 可选，同一别名对不能同时出现。
- text 输入 split release 的第一片即可；builder 发现全部 shard 并按序物化。单文件也有一条
  `shards[0]` 记录，`path` 始终与 `shards[0].path` 相同。
- 默认文件名是 `<模型名>-<role>[-<精度标签>][-0000N-of-0000M].gguf`，不是 SHA 字符串。
- 内容相同文件可 hard-link 去重；已有不同字节的目标不会被覆盖，manifest 原子替换。
- 没有外部 `ple/ngram` role 时，Qwen4Exp 可使用主 GGUF 内嵌 PLE；有该 role 时它才是实际选中的表。
- 清单 SHA-256 是**整个 GGUF 文件**的摘要，与直接读取 `per_layer_token_embd` 对象的摘要不是同一个值。
  它用于产品记录/校验；直接 GGUF 表没有另一份模型自述摘要可供交叉比较，且两种摘要不会共享
  持久会话身份。
- Vision 与 MTP/DFlash2 仍分别由 `--vision`、`--spec mtp|dflash2` 启用；清单存在不代表无条件分配对应运行时资源。
- **命令行组件覆盖优先级**：加载 `.gguf-bundle` 或 `.ninfer-bundle` 时，若通过额外参数显式指定了对应组件（`--vision-model`、`--draft-overlay`、`--overlay`、`--ple-table` / `--ngram-table`、`--loop-adapter`、`--sidecar`），**优先使用参数指定的组件替代清单中的同名/同角色组件**，不会加载或校验被替代的 bundle 组件。例如可直接对含 MTP 的 `.gguf-bundle` 传入 `--spec dflash2 --draft-tokens 7 --draft-overlay /path/to/dflash2.gguf` 切换为 DFlash2，无需另建清单。

完整产品示例：

```bash
./build/apps/ninfer-serve /dist/Qwen4-35B-A3B-unc.gguf-bundle \
  --devices 0,1,2,3 --vision --spec mtp --draft-tokens 2 \
  --sidecar /var/cache/ninfer/qwen4-native --sidecar-mode auto
```

移动时完整复制 manifest 与所有 role/shard；不要只复制清单。旧 `.ninfer-bundle` 的行为不变。

## 10. 检查、迁移和故障处理

### 10.1 推荐的检查命令

在仓库根目录：

```bash
# 查看 v3/v4、文件数、对象数、压缩、derived views、I/O hints 等
python3 -m tools.artifact.inspect /artifacts/model.ninfer --json

# 校验单个 artifact 中带校验和的对象
python3 -m tools.artifact.inspect /artifacts/model.ninfer --verify

# 校验 bundle manifest 和各组件
python3 -m tools.artifact.inspect /dist/model.ninfer-bundle --verify --json

# 启动时也执行 bundle/对象校验
NINFER_VERIFY_CHECKSUMS=1 \
  ./build/apps/ninfer-serve /dist/model.ninfer-bundle
```

该 inspect 工具面向 `.ninfer`、`.ninfer-bundle` 和 `.gguf-bundle`；它不是直接 GGUF tensor 或
`.nids` 的通用检查器。

### 10.2 安全迁移规则

- 权重文件应当视为不可变输入，不要在 Engine 运行期间原地覆盖；Reader、disk expert 和 mapped
  resource 可能稍后才会读取它们。
- 更新模型时生成新文件集，再切换启动入口；不要只替换同一路径中的一个 shard/part。
- GGUF 整组迁移，NInfer 入口与续卷整体迁移，bundle 整棵目录迁移。
- sidecar 可以删除后重建，但 disk KV、prefix cache 和专家 profile 不是 sidecar，不要混在一个
  目录里随意清理。
- `.ninfer`/bundle 不需要 `--gguf-hf-dir`；这些选项不会把额外 HF 文件变成第二个 config 来源。

### 10.3 常见错误对应关系

| 现象 | 首先检查 |
|---|---|
| `GGUF metadata lacks ...` | release 是否缺关键数学字段；Qwen3.5 可选择匹配的 `--gguf-hf-dir` override |
| `lacks ... tokenizer.json/chat_template.jinja/generation_config.json` | 使用 HF override 时，四个前端资源是否都作为独立文件存在 |
| config 宽度、layer pattern、head count 不一致 | HF config 是否属于另一个模型/量化版本，不要强行绕过 |
| `split.no`、`split.count`、`split.tensors.count` 不匹配 | 是否混片、换序、改名或缺了原始分片信息 |
| `continuation header does not belong` / 长度不符 | `.part-*` 是否来自另一个 artifact、另一个版本或被截断 |
| `expected NInfer v3/v4 entry magic` | 是否误开了 part/blob、文件损坏，或把非 NInfer 文件改名 |
| `NInfer v2 artifact is not supported` | 使用 v2→v3 升级工具，不是改后缀 |
| sidecar key/payload span/checksum 错误 | 用 `--sidecar-mode refresh` 审计并修复；同时检查磁盘和并发写入 |
| 同构模型切换后担心旧派生权重 | 当前 v2 key 会按源内容隔离；旧 v1 目录不会被读取，可清理 |
| 直接 GGUF/`.gguf-bundle` 与 `--disk-kv-path` 冲突 | 转成 `.ninfer`，或移除持久 disk-KV 选项 |
| bundle 缺少 `text` / component | 清单是否完整、相对路径是否仍指向实际组件文件 |
| v4 derived view 在某 GPU 未使用 | 检查目标架构和回退对象，不要手工搬一个 prepacked view 当通用权重 |

## 11. 最简选择建议

- 已有受支持的 Qwen3.5/Qwen4Exp GGUF text，且不想转换：直接打开 GGUF；重复启动可加 sidecar。
- 需要免 HF 的 Qwen4Exp text + Vision + MTP + PLE 完整产品：使用 `.gguf-bundle`。
- 需要 DFlash2、DSpine、loop overlay、持久 disk-KV，或其他没有原生计划的架构：转换为 `.ninfer`。
- 需要兼容、通用的现有模型产物：使用 v3 `.ninfer`。
- 需要压缩目录/对象、2 MiB 对齐、derived views、I/O hints 等优化：使用对应流程生成的 v4。
- 文件系统或传输限制单文件大小：使用 GGUF 原生分片或 `.ninfer` 续卷，但始终打开第一片/入口。
- 已转换的 text、Vision、draft、loop、PLE 使用 `.ninfer-bundle`；原生 GGUF 组件使用
  `.gguf-bundle`。两者都必须完整分发 manifest 与全部组件文件。

无论哪种形式，都不要用文件扩展名猜测内容，也不要把 sidecar、续卷或 bundle 中的单个组件文件
当作完整模型入口。
