# 离线推理引擎设计

GPT 已接入分页 KV，并支持同一批混合 prefill 和 decode。Scheduler 负责组批、提交结果和缺块时的抢占恢复。nanoGPT 续写示例驱动这套接口，通用 Engine 和 ModelRunner 待接入。

## 组件与接口

下图列出当前调度、模型和 KV 块管理之间的关系。

```mermaid
classDiagram
    direction LR

    class Scheduler {
        -RequestQueue waiting
        -RequestQueue running
        -size_t max_batch_size
        +add_request(request)
        +has_unfinished_requests() bool
        +schedule() ModelInput
        +update_from_output(input, output)
        +preempt()
    }
    class CacheManager {
        +try_prepare_prefill(req) bool
        +get_computed_blocks(req) BlockIds
        +pin(req, hits)
        +allocate(req, scheduled_tokens, reserve_next_token) bool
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
    class GPT {
        +forward(input) Tensor
    }
    class ModelInput {
        +batches() ModelInputItems
        +cu_seqlens_q() Offsets
    }
    class ModelOutput {
        +ModelOutputItems batches
    }
    class Request {
        +RequestId id
        +TokenIds token_ids
        +int prompt_len
        +int num_computed_tokens
        +int max_new_token
        -BlockIds block_ids_
    }

    Scheduler ..> ModelInput : 组批
    Scheduler ..> ModelOutput : 提交结果
    GPT ..> ModelInput : 分页前向
    Scheduler --> CacheManager : 请求用块
    Scheduler *-- Request : 管理请求
    CacheManager --> BlockManager : 块池操作
    CacheManager ..> Request : 更新块表

    style Scheduler fill:#eaf2ff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style CacheManager fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style BlockManager fill:#e9f7f3,stroke:#438776,color:#173e37,stroke-width:1.5px
    style GPT fill:#dceaff,stroke:#4978af,color:#142e4b,stroke-width:1.5px
    style Request fill:#f4f6f8,stroke:#788697,color:#25354a,stroke-width:1.5px
```

**`Request` 持有块表，`BlockManager` 持有物理块和 K/V 存储，`CacheManager` 把两者接起来。** Scheduler 用块号取得物理地址。GPT 按请求的块地址和层偏移读写分页 KV。调用方采样后构造 `ModelOutput` 并交回 Scheduler。

## KV 块按本轮需求分配

`BlockManager` 建池时按字节预算分配存储。每块字节数为 `2 × block_size × num_layers × kv_width × dtype_size`，总块数是预算除以每块字节数后向下取整。这里 `block_size` 是每块的 token 数，`kv_width` 是单个 token 在单层的 K 向量宽度，系数 2 同时计入 K 和 V。请求领块时只拿块号，不再分配底层存储，也不按请求最大长度预留整段空间。

- **空闲队列记录可重新分配的块。** `free_blocks` 只放引用计数为 0 的块。从队头领新块，最后一份引用释放时放回队尾。
- **前缀索引记录可复用的满块。** `hash_to_id` 用前驱哈希和本块 token IDs 算出的键定位块号。释放最后一份引用时保留索引；只有该块重新分配用于写入时，才清理仍指向它的旧索引并重置块元数据。
- **查找、认领和补块分开。** `get_computed_blocks()` 从序列开头查连续命中的整块，范围包含 prompt 和已经生成的 token，并留出最后一个已知 token 做前向、取 logits。`pin()` 将命中块加入块表，把空闲命中块移出空闲队列，并按命中长度更新进度。`allocate()` 按本轮所需位置补块，只更新块表。容量不足时返回 `false`。
- **入场前检查容量。** `try_prepare_prefill()` 先计算新块和空闲命中块合计需要几个空闲名额，够用才调用 `pin()` 和 `allocate()`。如果本轮采样后还要 decode，入场时额外预留一个 token 位置。后续 decode 每轮按实际输入申请，缺块时由 Scheduler 抢占。

### 两条请求共用同一段前缀

用块管理单测里的分段写入举例。池里有 3 个块，每块存 4 个 token。A 的 prompt 是 `[11, 12, 13, 14, 21, 22, 23, 24, 31]`，B 的前 8 个 token 相同，最后一个是 `99`。

1. **A 分两轮算完 9 个 token。** 第一轮算 7 个 token，领到 `[0, 1]`，只发布已写满的 0 号块。第二轮算 2 个 token，填满 1 号块，并写到新领的 2 号块开头。这次只发布 1 号块。A 结束后，三个块都回到空闲队列，前两块仍可查到。
2. **B 入场前查到 `[0, 1]`。** 这只是查询结果，B 还没有引用。B 只需要算第 9 个 token，但本轮仍需要 3 个空闲名额：0、1 号块各用一个名额来认领，另一个名额用于写新 KV。如果某个命中块仍被别的请求持有，认领它就不消耗空闲名额。
3. **B 先 pin，再补块。** `pin()` 将 `[0, 1]` 写进 B 的块表，已计算长度推进到 8。`allocate(b, 1)` 再从空闲队列领到 2 号块。第 9 个 token 有了写入位置，但要等前向成功才算完成。

## 一轮调度的接口

下图是同步调用方驱动一轮调度的顺序，nanoGPT 续写使用同一套接口。

```mermaid
sequenceDiagram
    participant C as 调用方
    participant S as Scheduler
    participant K as CacheManager
    participant M as GPT

    opt 有新请求
        C->>S: add_request(request)
    end
    C->>S: schedule()
    loop 优先调度 running
        S->>K: allocate(req, scheduled_tokens)
        opt 申请不到块
            S->>K: release(尚未入批的队尾请求)
            S->>S: 清零计算进度并移回 waiting 队头
            S->>K: 重试 allocate
        end
    end
    opt 本轮没有抢占且 batch 还有位置
        S->>K: try_prepare_prefill(waiting 队头)
    end
    S-->>C: ModelInput
    opt 本轮有输入
        C->>M: forward(ModelInput)
        M-->>C: logits
        C->>C: 按需采样，构造 ModelOutput
        C->>S: update_from_output(input, output)
        S->>K: publish(req, previous_computed_tokens)
        opt 请求达到生成上限
            S->>K: release(req)
        end
    end
```

- **输入与输出。** `ModelInputItem` 携带请求 ID、本轮 token、`kv_len`、块地址和 `need_sample`。`ModelInput::cu_seqlens_q()` 划分变长 batch。`ModelOutputItem` 包含请求 ID、logits 和可选 `sample_token`。提交按 `req_id` 匹配输入和输出。
- **抢占与恢复。** 缺块时从尚未入批的 running 队尾释放 KV，必要时抢占当前请求自己。请求 ID、原始 prompt 长度和已生成的 token 都保留。本轮暂停接纳 waiting，下一轮从 waiting 队头恢复时用完整 token 历史查前缀，只补算未命中的部分。单条请求超出整个块池容量时抛异常。
- **提交与回收。** `item.kv_len()` 是本轮开始前的进度，包含已认领的前缀。提交先累加本轮实际算过的 token 数，再发布新满块，最后追加采样 token。达到 `max_new_token` 时归还 KV。调用方在调度下一轮或提交结果前，须确保设备已经用完对应的块。

## CPU 单测与接入顺序

`kv_cache_cpu_test` 用小块池检查前缀查找、认领、满块发布、首次 decode 预留，以及队尾抢占、自抢占和恢复。测试用构造的 `ModelOutput` 提交进度。`incremental_cpu_test` 和 `incremental_cuda_test` 另跑 GPT 的分页前向和反向。

CPU 构建完成后，可单独运行这组测试：

```sh
ctest --test-dir build/tests -C Release -R '^kv_cache_cpu_test$' --output-on-failure
```

通用 Engine、ModelRunner/Worker、取消、EOS 停止和异常退出时的 KV 清理仍待接入。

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
