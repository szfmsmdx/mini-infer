# 离线推理引擎设计

## 谁持有什么

| 组件 | 持有的状态与职责 |
| --- | --- |
| Engine | 接收提交和取消，驱动 `计划 → 执行 → 提交结果`，按请求 ID 返回 token 和结束事件。 |
| Scheduler | 由 Engine 持有。管理请求状态和等待、运行队列，决定本轮算哪些请求及各自的 token 范围。执行完成后更新进度，处理 EOS、长度上限和取消。 |
| KV Cache Manager | 持有空闲块、请求的逻辑块表和容量预留。Scheduler 向它申请写入空间；请求结束后通过它归还块。它不持有设备上的 K/V 张量。 |
| Model Runner | 持有模型权重和各层的物理 KV 池。把计划打包成设备输入，执行一批前向，按请求采样并返回结果。不持有或改写调度器的请求对象。 |
| Model / 算子后端 | 按输入的位置、序列边界和 KV 映射执行计算。请求共享模型权重；注意力只能读取本请求允许访问的 KV。 |

## 一轮调度的接口

单进程、单设备下的调用关系：

```text
调用者 ── submit / cancel ──> Engine
Engine ── schedule ──> Scheduler ── 申请 / 释放 ──> KV Cache Manager
Engine <── StepPlan ── Scheduler
Engine ── StepPlan ──> Runner ── 打包后的输入 ──> 模型 / 后端
Engine <── StepResult ── Runner
Engine ── 提交结果 ──> Scheduler ── 更新进度、释放已结束请求的块
调用者 <── token / 结束事件 ── Engine
```

- **`StepPlan`**：以请求为单位列出 `request_id`、本轮输入 token、起始逻辑位置、已有效的 KV 长度、块表；需要采样时附上该请求的采样参数和步号。Runner 据此生成序列边界、位置和 KV 写入槽位。不同请求可以同时处于 prefill 和 decode，**整个 batch 不带一个 `is_prefill` 开关**。
- **`StepResult`**：按请求 ID 返回实际完成的 token 数和新生成的 token。常规解码每条请求每轮产出 0 或 1 个 token；prompt 还没算完时只写 KV，不生成 token。
- **提交时机**：Scheduler 先预留位置，Runner 成功完成后才推进已计算长度、发布输出。一轮执行期间块表和写入槽位保持有效；取消在轮次边界生效，块必须等设备用完才能归还。执行失败就结束本次运行，不继续使用部分写入的 KV。

## Token 预算和 KV 容量是两笔账

Scheduler 为每个请求记录 prompt、已生成 token 和已经计算的前缀长度。请求入队后为等待态，拿到 KV 容量后进入运行态，完成或取消后退出。`待算 token 数 = prompt 长度 + 已生成长度 - 已计算长度`；已采样但还没喂回模型的 token 也在待算区间里。

调度顺序：先给运行中的 decode 各分配 1 个 token，再推进已经开始的 prefill，最后按到达顺序接纳新请求。每轮同时受**计算 token 数、活跃请求数、KV 容量**约束。活跃请求上限不超过每轮 token 预算，保证运行中的 decode 都能推进；长 prompt 按剩余预算切成 chunk，下一轮继续。

KV 池按固定大小的块编号。逻辑位置 `p` 的物理位置是 `(block_table[p / block_size], p % block_size)`；`block_size` 的单位是 token，`/` 是整数除法。各层使用相同的块 ID 索引各自的 K/V 池。参考实现按块表收集历史 KV 后计算注意力；paged attention 内核直接读块表，两者共用调度接口。

入场时预留 `ceil(最大允许长度 / block_size)` 个块的容量，实际块 ID 随写入分配。容量不足就排队，不抢占；单条请求的需求超过整个池则拒绝。按上限预留能保证已入场的请求继续写入 KV，但会降低池的利用率。

**待确认：** 达到上下文上限时是停止，还是重算窗口后继续。若采用建议的停止策略，预留 KV 时用 `min(上下文上限, prompt 长度 + 最大生成 token 数)` 作为长度上界。

## A 在生成时，B 怎么加入

固定每轮预算为 3 个输入 token，允许 2 条活跃请求，KV 容量充足。A 的 prompt 是 `[11, 12, 13]`；B 的 prompt 是 `[21, 22, 23, 24]`，在第 1 轮结束后提交。下面的采样结果是示意值。

| 轮次 | Runner 一次前向的输入 | 返回给调用者 |
| --- | --- | --- |
| 1 | A prefill `[11, 12, 13]`（位置 `0–2`） | A：`42`。已写 3 个位置的 KV，`42` 还没有 KV。 |
| 2 | A decode `[42]`（位置 `3`）＋ B prefill `[21, 22]`（位置 `0–1`） | A：`43`；B 无输出。 |
| 3 | A decode `[43]`（位置 `4`）＋ B prefill `[23, 24]`（位置 `2–3`） | A：下一个 token；B：首个 token。 |

## 实现顺序与验收

1. **增量计算。** 用现有 [`GPT`](../../../include/mini_infer/models/gpt.h)、固定权重和构造 token，对照相同位置的增量 logits 与完整 `forward`。保留训练用 `forward` 的契约，引擎不依赖 `examples/nanogpt`。增量计算的切入点见 [Issue #17](https://github.com/szfmsmdx/mini-infer/issues/17)。
2. **连续批处理。** 跑通上面的 A/B 用例，第 2、3 轮各只调用模型一次。与两条请求单独运行的 logits 对照；验证结束的请求能归还 KV 块，供等待请求复用。记录首 token 延迟、逐 token 延迟、吞吐和 KV 峰值。
3. **再接真实权重与在线入口。** 优先用现有 checkpoint 验证文本进、文本出（如有可用权重）。`submit()`、`cancel()` 和 `step()` 是核心接口；离线 `generate()` 循环调用它们，HTTP Server 则负责分词、增量解码、流式回包和断连转取消，不另写调度循环。

后续扩展落在不同位置：**prefix caching** 由 KV Cache Manager 匹配并共享已计算的只读块，Scheduler 跳过可复用的计算，但仍需生成用于采样的 logits；**抢占**由 Scheduler 决定，KV Cache Manager 回收块；**CUDA Graph** 由 Runner 管。**推测解码**需要扩展计划和结果，区分候选 token 与验收通过的前缀，不能把全部候选都提交为有效 KV。跨卡时，再由 Executor 把计划发给 Worker。

参考：[vLLM V1 调度](https://docs.vllm.ai/en/stable/design/arch_overview/#scheduler)与 [SchedulerOutput](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/output.py)、[SGLang 的调度批次到执行批次](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tp_worker.py)、[nano-vllm Engine](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py)。
