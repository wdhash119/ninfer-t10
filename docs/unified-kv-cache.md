# Qwen4Exp 统一 KV 缓存池

Qwen4Exp 的多会话 QSA KV 使用统一物理页池，而不是为每个 `sequence × max_context` 预留一份独立缓存。
Qwen3.5 核心已有的共享分页池不在本次改动范围内，其他专用模型核心的行为不变。

## 容量

- `max_context` 仍是**单个会话**的逻辑 token 上限。
- `--kv-capacity N` 是**所有会话共享**的物理 token 容量，必须不小于 `max_context`。
- 未显式指定容量时，保持兼容：总容量为 `max_context × max_concurrency`。
- 每个 rank 有独立的物理帧分配器；同一 rank 上所有 QSA 层共享帧编号，每个会话只保存自己的逻辑页表。
- 容量不足时，执行入口在排队 CUDA 工作之前返回 `server_overloaded`。预检以**整批**为单位：一批里
  所有会话的写入窗口加起来超过容量时，这一批里的每个请求都会收到 `server_overloaded`，即使单看其中
  任何一个都装得下。当前请求失败不会停止 Engine，后续请求可以继续使用已释放的容量。

## 完整前缀复用

ContextImageStore 保存完整模型状态，因此相同前缀不仅能减少显存，还能跳过对应 prefill：

1. 一个 prompt 完成后，当前活跃状态按 **token 序列 + media identity** 发布到前缀注册表。
2. 另一个会话遇到相同的严格 token 前缀时，直接 attach 已发布的 QSA 页，并恢复其余 GDN、indexer、
   PLE 状态；命中时无需重新计算这段 prefill。
3. 注册表与源会话分离持有引用，源会话 reset 或结束不会使其他会话的共享页失效。store image 被替换或
   淘汰时，对应发布会被撤销。
4. 前缀的最后一个未满 64-token 页恢复为私有页。后续不同输出、回滚或分歧写入通过 COW 复制后再写，
   不会修改其他会话的历史。
5. 如果某个前缀没有完整物化，发布会被跳过，自动回退到现有 host image 恢复，不会让请求失败。

最后一个 token 仍按现有执行语义重新计算 logits，因此“完全相同输入”不一定显示 100% cached tokens。
追加新内容时，只有原始 token 序列严格保持不变的前缀才会复用；自然语言后缀可能改变尾部 BPE 合并，
这不是缓存错误。

## 校验

- `ninfer_qwen4_exp_shared_kv_test`：容量复用、发布后源 reset、精确前缀 attach、COW、私有尾页、
  缺帧回退、容量预检及 media 隔离。
- 真实 4×T10、4 级 pipeline、双 slot：第二个会话 attach 已发布前缀并命中 cached tokens；后续请求继续成功。
- 容量耗尽实测（2026-12-13，4×T10，`--kv-capacity 2048 --max-context 2048 --max-concurrency 2`，
  942-token prompt、`max_tokens 600`）：这条请求单独执行返回 200（6.6 s）；隔 0.4 s 并发两条时两条都
  返回 HTTP 429，`code=server_overloaded`、`type=rate_limit_error`、message 为
  `Qwen4Exp shared KV capacity is exhausted; request was not started`；紧随其后的短请求返回 200
  `hello`（147 ms），Engine 未退出。放宽到 `--kv-capacity 3072` 后，同样的并发两条都返回 200
  （各 12.8 s），说明被拒的是那一批的总窗口而不是请求本身。运行记录：
  `/tmp/ninfer-shared-429-serve.log`、`/tmp/ninfer-shared-429-solo2048.json`、
  `/tmp/ninfer-shared-429-stagger2.json`。
- 共享池单测通过 ASan/UBSan 与 leak 检查。
