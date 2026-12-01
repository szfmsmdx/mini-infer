# 离线推理引擎设计

先做一个独立于 `examples/nanogpt` 的离线引擎。C++ 调用者可以提交 token 并拿到生成结果；以后 CLI 和 HTTP Server 复用同一个引擎，不各写一套生成循环。

## Engine 决定算什么，Runner 负责算出来

| 角色 | 职责 |
| --- | --- |
| 调用入口 | 文本入口负责分词和解码；C++ 调用者也可以直接提交 token IDs。 |
| Engine | 接收请求，维护 token 序列、生成进度和停止条件，持有请求的 KV 缓存。每轮确定要算什么，调用 Runner，再更新请求并发出结果。 |
| Scheduler（Engine 内部） | 有多条请求时，决定谁入场、本轮各算多少 token。**单请求阶段有这个职责，但不需要单独的类。** 等出现等待队列、批大小和 token 预算，再从 Engine 拆出。 |
| Model Runner | 持有已加载的模型。根据本轮的 token、位置和 KV 视图组装输入，执行一次 prefill 或 decode，再采样并返回结果。它能写指定的 KV 位置，不改请求状态。 |
| Model / 算子后端 | 模型层计算 Q/K/V、读写各层的缓存，复用现有 CPU/CUDA 算子。权重在请求间共享，KV 按请求隔离。 |

参考 nano-vllm 的 [Engine](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py) 和 [Runner](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py)：调度、执行、更新状态组成一轮。我们的单设备版本由 Engine 直接调用 Runner，不引入 [vLLM V1](https://docs.vllm.ai/en/stable/design/arch_overview/) 的 Executor 和 Worker 层。

## 一次 `step()` 怎么推进

以请求 A 为例，prompt 为 `[11, 12, 13]`，位置从 0 开始。假设它没有达到停止条件。

| 轮次 | Engine 交给 Runner | 本轮计算结果 | Engine 更新后的进度 |
| --- | --- | --- | --- |
| Prefill | `[11, 12, 13]`，位置 `0–2`，空 KV | 写入这 3 个位置的 KV，从末位置的 logits 采样 `42` | KV 有 3 个 token，已生成 1 个 |
| Decode | `[42]`，位置 `3`，已有 3 个 token 的 KV | 写入位置 `3` 的 KV，复用历史 K/V，采样下一个 token | KV 有 4 个 token，已生成 2 个 |

**采样得到 `42` 时，还没有它的 KV。** 下一轮才把 `42` 喂给模型。Engine 分别记录已写入 KV 的 token 数和已生成的 token 数。采到 EOS（如果模型有定义）或达到生成上限时，不再启动下一轮，并释放该请求的缓存。

## 离线和在线共用同一循环

- `submit()`：提交 token IDs 和生成参数，返回请求 ID。
- `step()`：执行一轮，返回按请求 ID 标记的新增 token 或结束事件。
- `generate()`：离线便捷入口，提交请求后反复调用 `step()`，汇总结果。

后续 HTTP Server 在轮次之间提交或取消请求，根据请求 ID 流式返回结果。请求的调度和状态更新仍由 Engine 负责。

## 第一版范围（建议）

先做单进程、单设备、单请求，用连续 KV 缓存。建议复用库里的 [`GPT`](../../../include/mini_infer/models/gpt.h) 和 [`LoadCheckpoint`](../../../include/mini_infer/io/checkpoint.h)，不依赖示例的生成代码，也不改训练用的 `forward`。在同一模型、同一设备、同一 token 序列和位置下，对照增量 logits 与完整 `forward` 的对应行，再记录首 token 延迟、逐 token 延迟和 KV 占用。增量前向的切入点见 [Issue #17](https://github.com/szfmsmdx/mini-infer/issues/17)。

下一步用离线调用验证多请求：A 开始生成后提交 B，确认 B 能在 A 结束前被调度，再决定如何把不同请求合成一批。分页 KV、跨设备执行和 HTTP 都不挡第一版。

开工前还要定两件事：首个验收模型用现有 GPT，还是直接接 Hugging Face 权重；达到模型上下文上限时，是结束请求，还是重算窗口后继续。建议先用现有 GPT，到上限就停。
