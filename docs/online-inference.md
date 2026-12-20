# 在线推理设计

`Server` 接收文本，`AsyncEngine` 驱动一个常驻的 `Engine`。离线调用方仍可直接提交请求、逐轮取回结果。

**Scheduler 独占 Request，Engine 按值返回 RequestResult，Server 只消费本请求的增量输出。**

## 架构与数据流

```text
客户端 → Server
    ├─ POST /generate → prompt 原文
    └─ POST /chat     → messages → Tokenizer.apply_chat_template()
    ↓ 完整的 prompt 文本
Server → Tokenizer.encode(prompt)
    ↓ token_ids + max_new_token
AsyncEngine.submit() → 为本次请求返回 Response，Server 等待输出
    ↓ 推理线程取出待提交的输入
Engine.submit() → 校验输入 → Scheduler.add_request()
    ├─ 拒绝 → 无 ID 的 kError → 直接写回对应 Response
    └─ 接受 → Scheduler 创建并持有 Request → 返回带 req_id 的 kWaiting
                 ↓
AsyncEngine 登记 req_id → Response 的映射
                 ↓
Engine.step()
    ├─ Scheduler.schedule() → ModelInput
    ├─ Worker.execute(ModelInput) → ModelOutput
    └─ Scheduler.update_from_output() → 更新 Request，产生 RequestResult
    ↓ std::vector<RequestResult>
AsyncEngine 按 req_id 分发
    ├─ Response A → Server 增量解码 → SSE → 客户端 A
    └─ Response B → Server 增量解码 → SSE → 客户端 B
```

图中展示了有前向计算的一轮。空批次会跳过 Worker 和结果更新，`step()` 仍会返回调度阶段产生的抢占或失败状态。

| 角色 | 持有的对象 | 职责 |
|---|---|---|
| `Server` | HTTP 服务、项目自研的 C++ `Tokenizer`、`AsyncEngine` | 校验请求、分词、管理连接，将生成结果解码后通过服务器发送事件（SSE）流式回传 |
| `AsyncEngine` | 一个 `Engine`、推理线程、待提交和取消的请求、`req_id → Response` 映射 | 串行调用 Engine，按请求分发结果，管理推理线程的启停 |
| `Engine` | `Scheduler`、`Worker` | 校验 token 和上下文限制，协调单轮调度、前向和结果更新 |
| `Scheduler` | 等待队列、运行队列、`CacheManager` | 管理 `Request`、组批、抢占恢复、生成结束和 KV 回收 |
| `Worker` | 模型、采样配置、logits 缓冲区 | 执行前向、采样并标记 EOS |

## Request、RequestResult 和 Response

| 对象 | 保存什么 | 由谁访问 |
|---|---|---|
| `Request` | ID、当前状态、生成上限、完整 token 历史、计算进度和 KV 块表 | Scheduler 持有，仅推理线程访问 |
| `RequestResult` | 一次提交、取消或单轮推理产生的状态快照，最多携带一个新增 token | Engine 返回给调用方，在线时由 AsyncEngine 分发 |
| `Response` | 一个在线请求尚未消费的输出、结束状态和等待通知 | AsyncEngine 写入，Server 取走 |

`Request::token_ids_` 保存 prompt 和已生成的 token，`prompt_len_` 标出分界。抢占时调度器归还 KV、重置计算进度，保留 ID 和完整历史供恢复使用。HTTP 线程无需读取或锁住这份历史。

`RequestResult` 按值携带四个字段。即使调度器已在本轮结束时移除 `Request`，调用方仍能处理最后一条结果。

| 字段 | 用途 |
|---|---|
| `req_id` | 标识这条结果属于哪个请求。提交被拒绝时尚未创建 `Request`，因此可为空 |
| `status` | 记录产生结果时的状态，调用方无需回查调度队列 |
| `token_id` | 仅携带本轮新增的普通 token。抢占、纯 prefill 或采到 EOS 时可为空 |
| `error_message` | 随 `kError` 返回失败原因，包括创建 `Request` 之前的输入校验错误 |

每个在线请求对应一个 `Response`。例如 A 连续生成 a1、a2 时，若 Server 尚未读取，缓冲区要保留 `[a1, a2]`。只保留最新一条 `RequestResult` 会丢失 a1。

## 服务启动

`mini_infer_server` 通过 cpp-httplib 提供 HTTP 服务。首次配置时 `BUILD_SERVER` 默认跟随 `BUILD_TESTING`。显式传入 `-DBUILD_SERVER=OFF` 可跳过 HTTP 依赖。

```sh
cmake -S . -B build/server -DBUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/server --config Release --target mini_infer_server
```

以 SmolLM2-135M-Instruct 为例，将 `config.json`、`model.safetensors`、`tokenizer_config.json` 和 `tokenizer.json` 放到 `build/models/SmolLM2-135M-Instruct/`。配置中的 `model_dir` 相对于 YAML 所在目录解析。示例使用 CUDA，最大序列长度为 512，每轮最多处理 4 条序列和 512 个输入 token。

在仓库根目录启动服务。

```powershell
# Windows，Visual Studio
.\build\server\src\server\Release\mini_infer_server.exe --config examples/smollm-server.yaml
```

```sh
# Linux，Ninja 或 Make
./build/server/src/server/mini_infer_server --config examples/smollm-server.yaml
```

可在 YAML 顶层配置监听地址。省略 `server` 时使用以下默认值。将 `port` 设为 0 时由系统分配端口。

```yaml
server:
  host: 127.0.0.1
  port: 8080
```

服务进程通过 `Logger` 输出斜体字符 Logo 和启动进度。`[+N ms]` 表示从开启终端日志到当前阶段的累计耗时。日志列出模型与设备、分词器、上下文与调度上限、权重加载、试跑峰值、KV 预算及实际块数。Windows 控制台直接输出 Unicode。设置 `NO_COLOR=1` 或重定向日志时，输出不含颜色控制码。

HTTP 开始监听且推理引擎可接收请求后，终端会打印 `Ready` 和绿色的 `HEALTHY`。另开一个终端可以查询服务状态。

```sh
curl -i http://127.0.0.1:8080/health
```

`GET /health` 查询 AsyncEngine 是否仍在接受请求，不提交推理任务。正常时返回 HTTP 200 和 `{"status":"healthy"}`。推理线程异常退出或引擎已停止、HTTP 仍在监听时返回 HTTP 503 和 `{"status":"unavailable"}`。

Server 在发送响应头前记录客户端地址、方法、路径、HTTP 版本和状态码。每次健康检查也会记录。正常请求使用 `INFO`，客户端错误使用 `WARN`，服务端错误使用 `ERROR`。参数校验失败时附上原因。日志省略查询串、请求头和请求正文。

流式请求先记录 HTTP 状态，生成结束时再记录 SSE 结果、已生成的 token 数和可用的请求 ID。流中断时记录中断并通知 AsyncEngine 取消请求。

```text
启动入口读取 YAML
  ├─ setting    → LoadInferenceConfig → InferenceConfig
  ├─ model_spec → LoadModelConfig 读取模型目录下的 config.json → ModelConfig
  └─ tokenizer_dir 或模型目录 → LoadTokenizer → Tokenizer

InferenceConfig + ModelConfig
  └─ AsyncEngine 创建并持有 Engine
       ├─ 校验有效上下文和单轮 token 预算
       ├─ 创建 Worker，加载权重和采样配置，试跑计算 KV 预算
       └─ 创建 Scheduler → CacheManager → BlockManager

Tokenizer 与模型词表大小一致、Engine 就绪
  └─ 启动推理循环 → Server 开始接收请求
```

启动时只加载一次模型和分词器。用 `model_spec.base_model.tokenizer_dir` 指定独立分词器目录，省略时使用模型目录。`LoadTokenizer` 当前支持 Hugging Face 的 `GPT2Tokenizer` 和 `GPT2TokenizerFast` 配置。

GPT-2 分词器读取同目录下的 `tokenizer_config.json` 和 `tokenizer.json`，支持 SmolLM2 的逐位数字切分和特殊 token。若配置中有字符串形式的 `chat_template`，分词器在加载时用 Minja 解析一次。每个对话请求单独创建渲染上下文。

当前采用完整 prefill。令 `L = min(max_seq_len, context_length)`，`Engine` 要求 `max_batched_tokens >= L`。这样请求被抢占后，即使前缀全部失效，也能在一个空批次中重算完整历史。

## 提交、分发和取消

### 接口契约

| 调用 | 调用方 | 返回值与职责 |
|---|---|---|
| `AsyncEngine::submit(token_ids, max_new_token)` | Server | 入队后立即返回本请求的 `shared_ptr<Response>`。此时可能还没有 `req_id`，停止接收后提交会抛出异常 |
| `Engine::submit(token_ids, max_new_token)` | 推理线程 | 接受时返回带 ID 的 `kWaiting`。拒绝时返回无 ID 的 `kError` 和原因 |
| `Engine::has_unfinished_requests()` | 推理线程 | 判断调度器是否还有等待或运行中的请求，决定是否继续推进 |
| `Engine::step()` | 推理线程 | 返回 `std::vector<RequestResult>`，只包含本轮有进展的请求。按 ID 分发，不能依赖批次下标 |
| `Response::wait_for(results, timeout)` | Server | 通过交换容器取走全部未读的 `RequestResult`。超时返回 `false`，读到终态后停止等待 |
| `AsyncEngine::cancel(response)` | Server | 标记该请求需要取消并唤醒推理线程。允许在取得 ID 前调用 |
| `Engine::cancel(req_ids)` | 推理线程 | 批量取消等待或运行中的请求，归还 KV。只返回实际取消的请求，按 ID 分发结果 |
| `AsyncEngine::stop()` | Server | 停止接收新请求并唤醒推理线程，析构时等待线程退出 |

### 推理循环

只有推理线程调用共享的 `Engine` 并访问 ID 映射表。待提交队列存放输入和对应的 `Response` 引用。请求交给 Engine 后，只有 Scheduler 决定它何时入批。

```text
等待新工作（仅在没有待处理操作且 Engine 没有未完成请求时阻塞）
  ↓
取出这一轮的取消和提交请求，释放队列锁
  ├─ 已断连且尚未提交 → 跳过提交，结束对应 Response
  ├─ 已断连且已有 ID  → 汇总 ID → Engine.cancel(req_ids) → 按 ID 回传取消结果
  └─ 新请求           → Engine.submit(...) → 登记映射或回传错误
  ↓
有未完成请求时调用一次 Engine.step()
  ↓
遍历 RequestResult，按 req_id 追加增量、更新状态，通知对应的消费者
  ↓
移除已结束请求的映射，进入下一轮
```

前向期间新到的操作留到下一轮处理。推理线程在提交前检查取消标记，已提交的请求则按 ID 批量取消。多个请求同时取消时，Scheduler 对运行队列和等待队列各扫描至多一次，保留其余请求的相对顺序。若请求先完成，迟到的取消不再产生第二个结束通知。

推理线程写入终态后即可移除映射。Server 仍持有 `Response` 的引用，可以读完剩余结果。最后一个引用释放时销毁缓冲区，慢连接不会延长 KV 块的占用时间。

## 流式回传

两个入口都接收 JSON，可用非负整数 `max_new_token` 限制生成长度。省略时使用 `setting.generation.max_new_token`，两处都省略时为 0，只执行 prefill。

### 原文续写

`POST /generate` 直接编码非空文本 `prompt`，不应用对话模板。

```sh
curl -N http://127.0.0.1:8080/generate -H 'Content-Type: application/json' -d '{"prompt":"Hello","max_new_token":16}'
```

### 多轮对话

`POST /chat` 接收非空的 `messages` 数组。每条消息的 `role` 取 `system`、`user` 或 `assistant`，`content` 为字符串。客户端每次提交完整历史，服务端不保存会话。

下面用 PowerShell 发送一次追问。

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$messages = @(
    @{ role = "user"; content = "法国的首都是哪里？" }
    @{ role = "assistant"; content = "巴黎。" }
    @{ role = "user"; content = "用英文怎么拼？" }
)
@{ messages = $messages; max_new_token = 64 } | ConvertTo-Json -Depth 4 -Compress | curl.exe -N http://127.0.0.1:8080/chat -H "Content-Type: application/json" --data-binary "@-"
```

`Tokenizer::apply_chat_template` 将 `messages` 和 `add_generation_prompt=true` 传给模型模板。SmolLM2-135M-Instruct 会在缺少首条 `system` 消息时补上默认指令，并在末尾添加 `<|im_start|>assistant\n`。分词器对渲染结果编码一次，保留模板里的特殊标记。Engine 按完整 token 序列校验上下文长度。

当前仅支持 Minja 能解析的单个文本模板。模板缺失、格式不支持、渲染失败或消息非法时，`/chat` 返回 HTTP 400，`/generate` 仍可用。

### SSE 事件

返回的 `text/event-stream` 使用 JSON 编码数据。以下示例展示一次成功响应的格式，文本内容仅为示意。

```text
event: text
data: {"text":" world"}

event: done
data: {}

```

JSON 字段错误、空 prompt 或无法分词返回 HTTP 400。推理线程停止接收请求后返回 HTTP 503。建立流后，若 Engine 拒绝请求或返回 `kError`，发送 `event: error` 和 `data: {"error":"原因"}`，随后结束流。成功的流只发一次 `done`。

**先处理本轮携带的 token，再处理结束状态。** 最后一个普通 token 和 `kSuccess` 可以同时到达。

| 状态 | AsyncEngine 与 Server 的处理 |
|---|---|
| `kWaiting` | 首次入队或被抢占。保留映射和连接，恢复时继续使用原 ID |
| `kRunning` | 将新增 token 交给对应请求的解码器，输出已完整的文本 |
| `kSuccess` | 发完剩余文本后结束流。采到 EOS 时没有 EOS token 回传，纯 prefill 也可直接成功 |
| `kError` | 唤醒当前请求并返回失败原因。发送响应头前可返回 HTTP 错误，流已开始则发送 SSE 错误事件并结束 |
| `kCancelled` | 结束等待，清理映射。连接已关闭时停止写入 |

### 两个请求如何共享一轮推理

假设 A、B 的 ID 分别为 17、23。A 最多生成 3 个 token，B 在 A 第一次前向期间到达。单轮 token 预算、批次和 KV 容量都足够。

| 轮次 | Scheduler 组批 | A 的 RequestResult | B 的 RequestResult |
|---|---|---|---|
| 1 | A prefill | `17, kRunning, a1` | 尚未提交 |
| 2 | A decode 和 B prefill | `17, kRunning, a2` | `23, kSuccess, nullopt`（EOS） |
| 3 | A decode | `17, kSuccess, a3` | 已结束 |

第二轮结束，调度器归还 B 的 KV，A 继续生成。即使 A 的客户端此时还没取走 a1，B 也可以先收到结束事件。第三轮 A 必须先收到 a3，再收到结束事件。

### 慢连接、断连与停服

- **慢连接**可能占用 HTTP 线程。每个 Response 有独立的缓冲区，从空变为非空时唤醒消费者。Server 释放锁后再解码和写网络。单请求输出沿用生成上限、上下文和 KV 容量约束，首版无额外积压阈值。
- **增量解码**按请求保留未完成的 UTF-8 字节。例如“中”的三个字节 `E4 B8 AD` 分三轮到达，前两轮暂存，第三轮才输出完整字符。一次 SSE 事件可以包含多个 token。非法字节和流结束时的残缺字符用 `U+FFFD` 替换。
- **断连**检查也覆盖首 token 等待期。每次等待最多 100 毫秒，超时后检查连接。流中断或写入失败时，Server 通过 Response 句柄通知 AsyncEngine 取消。
- **停服时**，进程收到 SIGINT 或 SIGTERM 后停止接收请求。推理线程在轮次之间取消未完成请求、唤醒等待方，退出后再销毁 Engine。
- **推理时发生致命错误**（如前向 OOM），`Engine::step()` 记录错误并终止进程。连接直接断开，不再发送 SSE 事件。是否生成 core dump 取决于系统配置。

## 参考链接

- [SmolLM2 在线服务配置](../examples/smollm-server.yaml)
- [SmolLM2-135M-Instruct 模型文件](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/main)
- [Minja 支持的模板语法](https://github.com/ochafik/minja/tree/143465ab2f924f7729a8ca5313a12fb83a106d6d#supported-features)
- [对照 Hugging Face 的模板渲染和 token ID](../tests/tokenizer/compare_chat_template.py)
- [HTTP 请求处理和 SSE 回传](../src/server/server.cpp)
- [AsyncEngine 与 Response 接口](../include/mini_infer/inference/async_engine.h)
- [推理循环与取消处理](../src/inference/async_engine.cpp)
- [在线推理测试](../tests/inference/online_inference_test.cpp)
- [终端与文件日志测试](../tests/utils/logger_test.cpp)
- [Engine 的提交、取消与单轮执行接口](../include/mini_infer/inference/engine.h)
- [Request 的 token 历史、计算进度与块表](../src/inference/request.h)
- [RequestResult 和 RequestStatus](../include/mini_infer/inference/request_result.h)
- [Engine 初始化与执行顺序](../src/inference/engine.cpp)
- [Scheduler 的抢占、恢复与结果更新](../src/inference/scheduler.cpp)
- [Tokenizer 的加载与类型分发](../src/io/tokenizer_loader.cpp)
