# 离线推理引擎设计

## 组件与接口

```mermaid
classDiagram
    direction LR

    class Engine {
        -int context_limit
        +submit(request) RequestId
        +cancel(id) Events
        +step() Events
    }
    class Scheduler {
        -RequestQueue waiting
        -RequestQueue running
        -int max_batch_tokens
        -int max_active_requests
        -OptionalTokenId eos_token_id
        +enqueue(request, output_limit) RequestId
        +cancel(id) Events
        +schedule() StepPlan
        +commit(result) Events
    }
    class KVCacheManager {
        -int block_size
        -FreeBlockList free_blocks
        -Reservations reservations
        -BlockTables block_tables
        +try_reserve(id, max_length) ReserveResult
        +ensure_slots(id, end_pos) BlockTable
        +release(id)
    }
    class ModelRunner {
        -Model model
        -KVPool kv_pool
        +run(plan) StepResult
    }
    class Request {
        +RequestId id
        +TokenIds token_ids
        +int prompt_len
        +int num_computed_tokens
        +int output_limit
        +SamplingParams sampling
    }

    Engine *-- Scheduler
    Engine *-- ModelRunner
    Scheduler *-- KVCacheManager : 预留与回收
    Scheduler *-- Request : 管理请求

    style Engine fill:#dceaff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style Scheduler fill:#eaf2ff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style KVCacheManager fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style ModelRunner fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style Request fill:#f4f6f8,stroke:#788697,color:#25354a,stroke-width:1.5px
```

**KVCacheManager 管额度和块表；实际的 K/V 张量在 Runner。** Runner 按 `StepPlan` 打包输入、执行模型和采样，不改 `Request`。批内请求共享模型权重，但注意力只能读各自的 KV。

## 一轮调度的接口

单进程、单设备下，一轮有计算任务时的调用顺序：

```mermaid
sequenceDiagram
    participant C as 调用者
    participant E as Engine
    participant S as Scheduler
    participant K as KV Cache Manager
    participant R as Runner
    participant M as 模型 / 后端

    opt 轮次之间有提交或取消
        C->>E: submit() / cancel()
        E->>S: 登记提交或取消
    end
    E->>S: schedule()
    opt 有预算接纳等待请求
        S->>K: try_reserve(id, max_length)
        K-->>S: 预留成功 / 等待 / 超过池容量
    end
    S->>K: ensure_slots(id, end_pos)（逐请求）
    K-->>S: 块表
    S-->>E: StepPlan
    E->>R: 执行 StepPlan
    R->>M: forward(ModelInput)
    M-->>R: logits
    R-->>E: StepResult
    E->>S: 提交结果并更新请求进度
    opt 有请求结束
        S->>K: 释放该请求的 KV 块
    end
    S-->>E: 新增 token / 结束事件
    E-->>C: 返回事件
```

- **`StepPlan`**：以请求为单位列出 `request_id`、本轮输入 token、起始逻辑位置、已有效的 KV 长度、块表；需要采样时附上该请求的采样参数和步号。Runner 据此生成序列边界、位置和 KV 写入槽位。不同请求可以同时处于 prefill 和 decode，**整个 batch 不带一个 `is_prefill` 开关**。
- **`StepResult`**：按请求 ID 返回实际完成的 token 数和新生成的 token。常规解码每条请求每轮产出 0 或 1 个 token；prompt 还没算完时只写 KV，不生成 token。
- **提交时机**：Scheduler 先分配本轮的写入位置，Runner 成功完成后才推进已计算长度、发布输出。取消在轮次边界生效，块必须等设备用完才能归还。执行失败就结束本次运行，不继续使用部分写入的 KV。

## 每轮怎么选 token

Scheduler 为每个请求用一个 `token_ids` 保存 prompt 和已生成 token，用 `prompt_len` 标记两者的分界。`待算 token 数 = token_ids 长度 - num_computed_tokens`；已采样但还没喂回模型的 token 也在待算区间里。

请求入队后为等待态，拿到 KV 容量后进入运行态，完成或取消后退出。

调度顺序：先给运行中的 decode 各分配 1 个 token，再推进已经开始的 prefill，最后按到达顺序接纳新请求。活跃请求上限不超过每轮 token 预算，保证运行中的 decode 都能推进；长 prompt 按剩余预算切成 chunk，下一轮继续。

## 长度上限与 KV 入场

Engine 先校验 prompt 长度，再算出这条请求最多能生成多少 token：

```text
context_limit = min(模型上下文上限, 引擎上下文上限)
output_limit  = min(max_new_tokens, context_limit - prompt 长度)
max_length    = prompt 长度 + output_limit
```

prompt 超过 `context_limit` 就拒绝。生成达到 `output_limit` 或遇到 EOS 就结束；不丢掉旧上下文继续生成。

Scheduler 在请求入场前，向 KVCacheManager 预留 `ceil(max_length / block_size)` 个块的额度。**能承诺的块数 = 空闲块数 − 已预留但尚未分配的块数。** 额度暂时不够就排队，不抢占；单条请求需要的块数超过整个池就拒绝。实际块在写入前分配，结束或取消时归还已用块和未用额度。已入场的请求不会因其他请求占满 KV 而中断，代价是已承诺但还没用到的额度不能给其他请求。

## 模型输入与 KV 寻址

`CausalLM::forward(const ModelInput&)` 接收整批输入。每个 `ModelInputItem` 持有本轮的一维 Int32 token Tensor，并借用该请求的 K/V 缓存。已有 KV 的有效长度 `kv_len` 就是本轮首个 token 的位置。Scheduler 等前向成功后再推进请求的已计算长度。

Runner 持有 KV 存储。组 batch 只组序列信息，不复制历史 K/V，也不拼临时缓存。Attention 后端按当前层的缓存布局直接读取历史 K/V，并把新 K/V 写回原存储：

- **连续缓存**：按当前层的 K、V 地址读写。已有 3 个 token 的 KV 时，下一次 decode 读取历史位置 `0–2`，把新 K/V 写到位置 `3`。
- **分页缓存**：序列用 `block_table` 定位，Attention 拿到当前层的 K/V 池基址和块大小。逻辑位置 `p` 对应块 `block_table[p / block_size]`、块内偏移 `p % block_size`；`block_size` 以 token 为单位。各层用同一组块号查各自的池。

## A 在生成时，B 怎么加入

固定每轮预算为 3 个输入 token，允许 2 条活跃请求，KV 容量充足。A 的 prompt 是 `[11, 12, 13]`；B 的 prompt 是 `[21, 22, 23, 24]`，在第 1 轮结束后提交。下面的采样结果是示意值。

| 轮次 | Runner 一次前向的输入 | 返回给调用者 |
| --- | --- | --- |
| 1 | A prefill `[11, 12, 13]`（位置 `0–2`） | A：`42`。已写 3 个位置的 KV，`42` 还没有 KV。 |
| 2 | A decode `[42]`（位置 `3`）＋ B prefill `[21, 22]`（位置 `0–1`） | A：`43`；B 无输出。 |
| 3 | A decode `[43]`（位置 `4`）＋ B prefill `[23, 24]`（位置 `2–3`） | A：下一个 token；B：首个 token。 |

## 实现顺序与验收

1. **增量计算。** 先实现连续 KV 的 CPU 和 CUDA 路径。用现有 GPT、固定权重和构造 token，在 CPU 上对照相同位置的增量 logits 与完整 `forward`。保留 `forward(const Tensor&)` 的契约，引擎不依赖 `examples/nanogpt`。
2. **连续批处理。** 跑通上面的 A/B 用例，第 2、3 轮各只调用模型一次。与两条请求单独运行的 logits 对照；验证结束的请求能归还 KV 块，供等待请求复用。记录首 token 延迟、逐 token 延迟、吞吐和 KV 峰值。
3. **再接真实权重与在线入口。** 优先用现有 checkpoint 验证文本进、文本出（如有可用权重）。`submit()`、`cancel()` 和 `step()` 是核心接口；离线 `generate()` 循环调用它们，HTTP Server 则负责分词、增量解码、流式回包和断连转取消，不另写调度循环。

后续扩展落在不同位置：**prefix caching** 由 KVCacheManager 匹配并共享已计算的只读块，Scheduler 跳过可复用的计算，但仍需生成用于采样的 logits；**CUDA Graph** 由 Runner 管。**推测解码**需要扩展计划和结果，区分候选 token 与验收通过的前缀。跨卡时，再由 Executor 把计划发给 Worker。

## 参考链接

- [GPT 模型接口](../../../include/mini_infer/nn/models/gpt.h)
- [增量推理讨论（Issue #17）](https://github.com/szfmsmdx/mini-infer/issues/17)
- [vLLM V1 调度](https://docs.vllm.ai/en/stable/design/arch_overview/#scheduler)
- [vLLM SchedulerOutput](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/output.py)
- [SGLang 的调度批次到执行批次](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tp_worker.py)
- [nano-vllm Engine](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py)
- [FlashAttention 连续与分页 KV 接口](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py#L1428-L1511)
