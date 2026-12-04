# 离线推理引擎设计

目前已实现 KV 块池和请求用块管理：按本轮需求分配块，发布、查找和复用满块前缀，并在请求结束后归还引用。Scheduler 只有构造函数和 `schedule()` 声明；Engine 和 ModelRunner 尚未接入。现有 GPT 仍使用连续 KV。

## 组件与接口

下图是离线引擎的目标关系。块池和请求用块接口以现有代码为准，Engine、Scheduler 和 ModelRunner 的完整接口仍是设计。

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
    class CacheManager {
        +get_computed_blocks(req) BlockIds
        +pin(req, hits)
        +allocate(req, scheduled_tokens) bool
        +publish(req, previous_computed_tokens)
        +release(req)
    }
    class BlockManager {
        -Blocks blocks_
        -FreeBlockList free_blocks
        -PrefixIndex hash_to_id
        +allocate_block(n)
        +pin_block(hits)
        +release_block(id)
    }
    class ModelRunner {
        -Model model
        +run(plan) StepResult
    }
    class Request {
        +RequestId id
        +TokenIds token_ids
        +int prompt_len
        +int num_computed_tokens
        +int output_limit
        +SamplingParams sampling
        -BlockIds block_ids_
    }

    Engine *-- Scheduler
    Engine *-- ModelRunner
    Scheduler --> CacheManager : 请求用块
    Scheduler *-- Request : 管理请求
    CacheManager --> BlockManager : 块池操作
    CacheManager ..> Request : 更新块表

    style Engine fill:#dceaff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style Scheduler fill:#eaf2ff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style CacheManager fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style BlockManager fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style ModelRunner fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style Request fill:#f4f6f8,stroke:#788697,color:#25354a,stroke-width:1.5px
```

**`Request` 持有块表，`BlockManager` 持有物理块和 K/V 存储，`CacheManager` 把两者接起来。** ModelRunner 按 `StepPlan` 打包输入、执行模型和采样，不改 `Request`。分页执行器如何通过块号访问每层 K/V 尚未接入。

## KV 块按本轮需求分配

`BlockManager` 建池时按字节预算分配存储。每块字节数为 `2 × block_size × num_layers × kv_width × dtype_size`，总块数是预算除以每块字节数后向下取整。这里 `block_size` 是每块的 token 数，`kv_width` 是单个 token 在单层的 K 向量宽度，系数 2 同时计入 K 和 V。请求领块时只拿块号，不再分配底层存储，也不按请求最大长度预留整段空间。

- **空闲队列记录可重新分配的块。** `free_blocks` 只放引用计数为 0 的块。从队头领新块，最后一份引用释放时放回队尾。
- **前缀索引记录可复用的满块。** `hash_to_id` 用前驱哈希和本块 token IDs 算出的键定位块号。释放最后一份引用时保留索引；只有该块重新分配用于写入时，才清理仍指向它的旧索引并重置块元数据。
- **查找、认领和补块分开。** `get_computed_blocks()` 只查从 prompt 开头连续命中的整块，留至少一个 prompt token 做前向、取 logits。`pin()` 只在新请求入场时认领命中的块；原本空闲的块要移出队列，同时把命中的 token 计入请求进度。首轮和后续轮次都由 `allocate()` 补本轮缺的块。它不查询前缀、不推进计算进度；容量不足时返回 `false`，不改请求和块池。

### 两条请求共用同一段前缀

假设池里有 3 个块，每块存 4 个 token。A 的 prompt 是 `[11, 12, 13, 14, 21, 22, 23, 24, 31]`，B 的前 8 个 token 相同，最后一个是 `99`。

1. **A 分两轮算完 9 个 token。** 第一轮算 7 个 token，领到 `[0, 1]`，只发布已写满的 0 号块。第二轮算 2 个 token，填满 1 号块，并写到新领的 2 号块开头。这次只发布 1 号块。A 结束后，三个块都回到空闲队列，前两块仍可查到。
2. **B 入场前查到 `[0, 1]`。** 这只是查询结果，B 还没有引用。B 只需要算第 9 个 token，但本轮仍需要 3 个空闲名额：0、1 号块各用一个名额来认领，另一个名额用于写新 KV。如果某个命中块仍被别的请求持有，认领它就不消耗空闲名额。
3. **B 先 pin，再补块。** `pin()` 将 `[0, 1]` 写进 B 的块表，已计算长度推进到 8。`allocate(b, 1)` 再从空闲队列领到 2 号块。第 9 个 token 有了写入位置，但要等前向成功才算完成。

## 一轮调度的接口

单进程、单设备下，一轮有计算任务时的计划调用顺序：

```mermaid
sequenceDiagram
    participant C as 调用者
    participant E as Engine
    participant S as Scheduler
    participant K as CacheManager
    participant R as ModelRunner
    participant M as 模型 / 后端

    opt 轮次之间有提交或取消
        C->>E: submit() / cancel()
        E->>S: 登记提交或取消
    end
    E->>S: schedule()
    loop 逐个准备本轮请求
        opt 为等待中的新请求安排首轮
            S->>K: get_computed_blocks(req)
            K-->>S: 连续命中的块号（尚未占用）
        end
        S->>S: 决定本轮 token 数，检查所需空闲块
        alt 容量够
            opt 新请求有命中
                S->>K: pin(req, hits)
            end
            S->>K: allocate(req, scheduled_tokens)
            K-->>S: 成功
        else 容量不足
            S->>S: 留到后续轮次
        end
    end
    S-->>E: StepPlan（仅含成功准备的请求）
    E->>R: 执行 StepPlan
    R->>M: forward(ModelInput)
    M-->>R: logits
    R-->>E: StepResult
    E->>S: commit(result)
    loop 前向成功的请求
        S->>S: 按实际完成的 token 数更新进度
        S->>K: publish(req, previous_computed_tokens)
    end
    opt 请求结束或取消，设备已用完这些块
        S->>K: release(req)
    end
    S-->>E: 新增 token / 结束事件
    E-->>C: 返回事件
```

- **`StepPlan`**：以请求为单位列出 `request_id`、本轮输入 token、起始逻辑位置、已有效的 KV 长度、块表；需要采样时附上该请求的采样参数和步号。Runner 据此生成序列边界、位置和 KV 写入槽位。不同请求可以同时处于 prefill 和 decode，**整个 batch 不带一个 `is_prefill` 开关**。
- **`StepResult`**：按请求 ID 返回实际完成的 token 数和新生成的 token。常规解码每条请求每轮产出 0 或 1 个 token；prompt 还没算完时只写 KV，不生成 token。
- **入场检查**：在 `pin()` 前确认「本轮要领的新块数 + 原本空闲的命中块数」不超过空闲总数，并在同一次调度中完成查询、认领和分配。不要把命中块号跨轮保存。`allocate()` 失败不会撤销之前的 `pin()`。已入场的请求也可能在跨块时暂时放不下，如何推进由 Scheduler 决定。
- **提交时机**：`previous_computed_tokens` 取本轮前向前的进度，包含已经 pin 的前缀。前向成功后才推进实际完成的 token 数、发布新满块和输出。取消在轮次边界生效，块必须等设备用完才归还。执行失败就结束本次运行，不继续使用部分写入的 KV。

## CPU 单测与接入顺序

`kv_cache_cpu_test` 用小块池检查：容量不足时不部分分配，跨块申请失败后可以重试，只发布满块，查询不占块，pin 后不能覆盖，以及重新分配会删掉旧前缀索引。测试只模拟前向成功后的进度，不加载 GPT 或模型权重。

CPU 构建完成后，可单独运行这组测试：

```sh
ctest --test-dir build/tests -C Release -R '^kv_cache_cpu_test$' --output-on-failure
```

接下来先实现 Scheduler、Engine 和 ModelRunner，暂不修改现有 GPT 执行路径。最后在新的离线推理 example 中把组件接起来，跑通请求提交、逐轮执行和结果返回。

## 参考链接

- [GPT 模型接口](../../../include/mini_infer/nn/models/gpt.h)
- [BlockManager 实现](../../../src/inference/block_manager.cpp)
- [CacheManager 实现](../../../src/inference/cache_manager.cpp)
- [KV 块管理 CPU 单测](../../../tests/inference/kv_cache_test.cpp)
- [增量推理讨论（Issue #17）](https://github.com/szfmsmdx/mini-infer/issues/17)
- [按需分配 KV 块的设计更新（Issue #25）](https://github.com/szfmsmdx/mini-infer/issues/25#issuecomment-7375151504)
- [KsanaLLM：DirectCacheManager 按请求分配与回收块](https://github.com/Tencent/KsanaLLM/blob/a61f40b046edfa37dfde1602eb6deea1975e4f6b/csrc/cache_manager/direct_cache_manager.cpp#L137-L270)
- [vLLM：KVCacheManager 按本轮 token 需求补块](https://github.com/vllm-project/vllm/blob/62c5e884da9041fbc35c95d8e5dc15fa4de43607/vllm/v1/core/kv_cache_manager.py#L428-L696)
- [SGLang：请求位置表与 K/V 存储池](https://github.com/sgl-project/sglang/blob/17a58cd1086bd4e2fbbf4835d888560556333133/python/sglang/srt/mem_cache/memory_pool.py)
- [vLLM V1 调度](https://docs.vllm.ai/en/stable/design/arch_overview/#scheduler)
- [vLLM SchedulerOutput](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/output.py)
- [SGLang 的调度批次到执行批次](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/tp_worker.py)
- [nano-vllm Engine](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py)
- [FlashAttention 连续与分页 KV 接口](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py#L1428-L1511)
