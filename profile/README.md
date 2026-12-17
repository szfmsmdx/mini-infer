# 推理性能采集

想看一次请求为什么慢，先用 **Nsight Systems（nsys）** 看 CPU 线程、CUDA 调用和 GPU 时间线；确定热点后，用 **Nsight Compute（ncu）** 单独重放对应算子。常驻监控走独立的 Prometheus 接口。

```text
主 YAML → profile: ../profile/profile.yaml
             ↓
       profile/run.py
         ├─ online   → nsys 启动 HTTP Server ← 你自己的请求
         ├─ offline  → nsys / ncu 启动 latency 或 throughput
         └─ operator → nsys / ncu 启动 profile_ops，无需模型和 ggml

mini_infer_server → GET /metrics ← Prometheus ← Grafana
```

工具只组织采集。结果是原生 `.nsys-rep` 或 `.ncu-rep`，ncu 还会打印原生性能表。看正式吞吐、延迟请单独运行 Benchmark；采集会影响时序，ncu 还可能重放 Kernel。

## 先抓一次 Matmul

从仓库根目录执行。下面使用 Linux、Ninja、CUDA Toolkit 12.4+ 和 RTX 3090（SM86），其他显卡请更换架构。将 `nvcc`、`nsys` 和需要的 `ncu` 加入 PATH。

```sh
python -m pip install pyyaml
cmake -S . -B build/profile -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF -DBUILD_SERVER=ON \
  -DBUILD_INFERENCE_BENCHMARKS=ON -DENABLE_PROFILING=ON -DENABLE_METRICS=ON
cmake --build build/profile --target profile_ops mini_infer_server latency throughput

python profile/run.py --config examples/smollm.yaml --mode operator --tool nsys
python profile/run.py --config examples/smollm.yaml --mode operator --tool ncu
```

默认重放 BF16 `[128, 576] @ [576, 1536]`，先预热 5 次，再执行 2 次。默认配置不开算子标签；要在 GPU Kernel 上方同时看到逻辑算子名，将 `instrumentation.operator` 设为 `[matmul]`。

- `--config` 指向**主 YAML**。`--mode`、`--tool` 覆盖独立配置中的同名字段。`--build-dir` 默认 `build/profile`。
- 每个 YAML 中的相对路径都相对于该 YAML 所在目录。运行结束打印报告路径，默认在 `build/profile/results/`，文件名包含场景和时间戳。
- 用 Nsight Systems / Compute GUI 打开文件。也可直接用 `nsys stats --report nvtx_kern_sum:base <报告.nsys-rep>` 或 `ncu --import <报告.ncu-rep> --page details` 查看原生表格。

## 在线：启动服务后自行发压

将示例模型权重、配置和分词器放在 `build/models/SmolLM2-135M-Instruct/`，或修改主配置的 `model_spec.base_model`。

```sh
# 终端 1
python profile/run.py --config examples/smollm-server.yaml --mode online --tool nsys

# 终端 2：看到 Ready for requests 后，使用服务实际打印的地址
curl -N http://127.0.0.1:8080/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_new_token":8}'
```

nsys 从进程启动开始采集。**Server 监听端口**，启动器等本次服务的 `/health` 返回 200 后提示就绪。可在另一个终端用任意脚本发请求；工具不读取数据集、不控制请求节奏。

`nsys.duration: null` 时，等最后一条 SSE 的 `done` 或 `error` 后，在终端 1 按 Ctrl+C。设为正数则从就绪开始计秒，到时停止采集并关闭本次 Server，不等待未完成请求。等到打印 `Report:` 再取文件。

## 离线：只重放要看的负载

```sh
python profile/run.py --config examples/smollm.yaml --mode offline --tool nsys
```

`offline.target` 选择程序，具体 case 来自主 YAML 的 `benchmark`。建议先把它指向短负载文件，避免采集整个基准矩阵，尤其是 ncu。

```yaml
# 例如保存为 benchmarks/short.yaml，主 YAML 设 benchmark: ../benchmarks/short.yaml
warmup: 1
repeat: 1
latency:
  e2e: [[32, 2]]
throughput:
  continuous:
    num_requests: 6
    ignore_eos: true
    fixed: {input_length: 16, output_length: 3}
```

| 配置 | 路径和含义 |
|---|---|
| `target: latency` | 单序列直接走 Worker；上例为 32 个输入 token 和 2 次 decode 前向 |
| `target: throughput, mode: fixed` | 固定批量，需提供 `throughput.fixed`；与 latency 一样无采样、每次前向后同步 |
| `target: throughput, mode: continuous` | 走 Engine 调度、采样与补位；第一个生成 token 来自 prefill |

启动显存试跑标为 `kv_probe`，不代表真实分页 Attention；`warmup` 是预热，`measure` 是正式轮次。构造历史 KV 在正式轮次外。Profile 运行不会覆盖离线基准报告。

## 怎样读 Timeline

在 Nsight Systems 中展开 `mini_infer` 域。将配置改为下面的组合，可以从批次一直跟到分页 Attention 的 GPU Kernel：

```yaml
instrumentation:
  system: all
  model: [forward, layer, attention, mlp, lm_head]
  operator: [matmul, packed_rope, paged_causal_attention, rms_norm, silu, greedy_sample]
  phase: all
  layers: all
```

```text
HTTP 线程   tokenize → enqueue → wait_response → send_response
推理线程    wait_requests → step → dispatch
                            ├─ schedule
                            ├─ execute → prefill / decode / mixed
                            │             ├─ forward → layer.12 → attention → paged_causal_attention
                            │             └─ sample
                            └─ update
GPU         HtoD → WriteBlockKV → PagedCausalAttentionKernel → … → DtoH
```

- CPU 上的 NVTX 区间表示主机执行范围，GPU 行显示实际运行的 Kernel 和拷贝。CUDA 异步提交，两者不必同时结束；父子范围重叠，不能相加。看 GPU 上对应哪段模型代码时，展开 GPU 的 NVTX 投影。
- `wait_requests` 是推理线程等工作，`wait_response` 是 HTTP 线程等结果。当前是同进程线程间协作。时间线上的空隙不能单独证明发生了锁阻塞。
- `mixed` 表示同一个批次同时含 prefill 和 decode，只执行一次 forward。看 `prefill_tokens` 和 `decode_tokens` 标记的 payload 可区分两类输入量。
- nsys 记录 CUDA 和 NVTX；Linux 还记录 OS Runtime。默认关闭 CPU 指令采样。宿主机限制 `perf_event_open` 时，CPU 上下文切换可能不可用，可用 `nsys status --environment` 检查。

### 只标第 12 层（从 0 编号）的 Decode Matmul

```yaml
instrumentation:
  system: []
  model: []
  operator: [matmul]
  phase: [decode]
  layers: [12]
```

这时 Timeline 只标 `decode.layer.12.matmul`。如果已经显示 `decode` 和 `layer.12` 两个父区间，算子名就简写为 `matmul`。名称在启动时注册，不为补充阶段和层号增加额外区间。

每项都接受 `all`、`[]` 或列表。单个列表内取并集；阶段和层号同时限制 Model、Operator。指定层号后，层外的 embedding、LM Head 等不匹配。独立算子没有推理阶段或层号，重放时这两项请设为 `all`。

| 字段 | 可选名称 |
|---|---|
| `system` | `kv_probe`、`warmup`、`measure`、`tokenize`、`enqueue`、`wait_requests`、`dispatch`、`wait_response`、`send_response`、`step`、`schedule`、`execute`、`update`、`sample`、`prefill`、`decode`、`mixed` |
| `model` | `forward`、`layer`、`attention`、`mlp`、`lm_head`、`linear`、`rms_norm_layer`、`embedding_layer` |
| `operator` | `matmul`、`rms_norm`、`embedding`、`rope`、`packed_rope`、`causal_attention`、`paged_causal_attention`、`greedy_sample`、`add`、`sub`、`mul`、`div`、`neg`、`sqrt`、`rsqrt`、`exp`、`log`、`sigmoid`、`silu`、`softmax`、`sum`、`mean`、`min`、`max`、`cross_entropy`、`cast` |
| `phase` | `prefill`、`decode`、`mixed`，三种互斥；`[decode]` 不含混合批 |
| `layers` | 非负层号，如 `[0, 12]` |

筛选只决定**打哪些 NVTX 标签**，不跳过推理，也不删掉其他 CUDA 活动。阶段标签还受 `phase` 限制；调度、等待等系统事件不依赖层号。

## 算子：控制重放与 ncu 采集

顶层 `operator` 决定执行什么，`instrumentation.operator` 只决定标什么。重放使用固定种子的合成输入，支持 `fp32` 和 `bf16`。例：两条序列各已有 17 个 KV token，本轮各输入 1 个 token。

```yaml
operator:
  name: paged_causal_attention
  dtype: bf16
  shape: [2, 1, 17, 4, 2, 8]
  warmup: 1
  repeat: 1
```

| 重放名 | shape |
|---|---|
| `matmul`、`linear` | `[M, K, N]`，Linear 含偏置 |
| `packed_rope` | `[batch, tokens_per_seq, heads, head_dim]`，head_dim 为偶数 |
| `paged_causal_attention` | `[batch, tokens_per_seq, kv_len, heads, kv_heads, head_dim]`，历史长度可为 0，使用框架的分页 KV |
| `add`、`sub`、`mul`、`div`、`neg`、`sqrt`、`rsqrt`、`exp`、`sigmoid`、`silu`、`rms_norm`、`sum_all`、`sum_last`、`mean_all`、`mean_last` | `[rows, cols]`；归约的标签为 `sum` 或 `mean` |

ncu 使用 `--nvtx --nvtx-include "mini_infer@measure/"` 选正式执行区间，因此在 ncu 模式下即使关闭 System 标签也会保留 `measure`。默认 `ncu.set: basic`，按需设置 `kernel_name`、`launch_skip`、`launch_count`。后两项按匹配的 **Kernel 启动次数**计数，而不是按逻辑算子计数。例如分页 Attention 会先写 KV，再算 Attention；设为 1 可能只抓到写 KV。

若出现 `ERR_NVGPUCTRPERM`，当前设备未授权读取性能计数器。请让宿主机管理员开通权限，或换有权限的节点。仍可单独跑 nsys 看 GPU 活动和时长；这不提供 ncu 的硬件计数器。

## 在线监控：不启动 Nsight 也能用

### 终端和文件日志

普通 `mini_infer_server` 构建就有日志。下列配置写在**主 YAML** 的 `server` 下，不需要开启 `ENABLE_PROFILING` 或 `ENABLE_METRICS`。

```yaml
server:
  logging:
    console: true
    file: "../build/logs/server.log"  # 默认 null，不写文件
    stats_interval_s: 10               # 默认 10 秒；0 只关闭 Engine 汇总
```

终端和文件可以同时开启。文件相对于主 YAML 定位，以追加模式写入。下面是两种日志的格式示例：

```text
SSE | 127.0.0.1:50362 POST /generate req_id=12 prompt=320 cached=240 hit=75.0% tokens=64 | done
Engine | Prefill: 8.0 tok/s | Generation: 6.4 tok/s | Running: 0 | Waiting: 0 | KV usage: 0.0% | Prefix hit: 75.0%
```

- **单请求**：`cached` 只记录首次 Prefill 实际复用的 token 数，`hit = cached / prompt`。抢占恢复不重复计入。未进入 Prefill 的请求不显示命中率。`tokens` 为生成的 token 数，不记录提示词或生成文本。
- **整个 Engine**：上例假设 10 秒内只有这一条请求。Prefill 只计实际调度的 80 个未命中 token；Generation 计生成的 64 个 token，包含 Prefill 产生的首个 token，不含被过滤的 EOS。按两次采样的实际时间差计算，长请求跨窗口计数，不等请求结束。空闲时不重复打印。
- **缓存**：`Prefix hit` 按窗口内所有 Prefill 的命中 token 总数除以查询 token 总数，包含抢占恢复的前缀查询；没有查询时显示 `n/a`。`KV usage` 是采样时仍被引用的物理块占比。请求结束后占用可以归零，空闲块中的前缀仍可复用。

服务主线程定期读计数快照，HTTP 线程汇总单请求结果。两者都不读取调度队列，也不清零累计指标。

### Prometheus 和 Grafana

编译时启用 `ENABLE_METRICS`，再将独立配置中的 `metrics.enabled` 改为 `true`。该端点和日志开关相互独立。可以直接启动服务：

```sh
build/profile/src/server/mini_infer_server --config examples/smollm-server.yaml
curl http://127.0.0.1:8080/metrics
```

Prometheus 用 `grafana/prometheus.yml` 抓取，Grafana 将 `grafana/datasource.yml` 放在 provisioning 的 `datasources/` 下。示例按同机部署，端口分别是 8080 和 9090；分开部署时改成各自可达的地址。

- `mini_infer_requests_waiting`、`mini_infer_requests_running` 分别观察调度队列和在跑请求。`mini_infer_batch_size` 是最近一次调度的批大小。
- `rate(mini_infer_generated_tokens_total[1m])` 是每秒生成 token 数；prefill 和 decode 计数统计实际调度的输入 token。
- `mini_infer_ttft_seconds` 从调度器入队计到首个输出 token，`mini_infer_itl_seconds` 统计同一请求相邻输出 token 的间隔。排除 HTTP、分词、进入调度器之前的等待和被过滤的 EOS。SSE 可能合并多个 token，不能把流式块间隔当成 ITL。
- `mini_infer_kv_blocks_used / mini_infer_kv_blocks_capacity` 看 KV 占用。前缀命中比例按命中 token 数除以命中与实际 prefill token 数之和计算。

## 实现边界

- `ENABLE_PROFILING` 和 `ENABLE_METRICS` 默认关闭、彼此独立。前者关闭时埋点为空实现，不依赖 NVTX；后者可单独用于 CPU 服务。
- 启动器把配置绝对路径和工具名传给子进程。C++ 在创建工作线程前把名字解析成位图并注册 NVTX 字符串，Worker 初始化时注册层名。算子热路径不解析 YAML、不匹配字符串、不分配标签、不新增 GPU 同步。
- `src/core/profiler/` 管理同线程 RAII 区间和线程局部筛选上下文。直接在现有 `forward`、计算区间和逻辑算子入口标记，不改变 Module 或 Engine 的调用方式。例如一次 `packed_rope` 可以分发多个 Kernel，只产生一个逻辑算子区间。
- 算子基准已移到 `benchmarks/ops/`，与 `profile/ops/` 共用输入和前向用例。前者负责 ggml 对比，后者只运行 mini-infer。性能采集不做自定义下游分析。

## 参考链接

- [主配置示例](../examples/smollm-server.yaml)
- [采集配置](profile.yaml)
- [离线 Benchmark 负载定义](../benchmarks/README.md)
- [Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Nsight Compute CLI 与 NVTX 筛选](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [NVIDIA 性能计数器权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)
