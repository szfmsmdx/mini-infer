# mini_infer

`mini_infer` 是一个用 C++17 从零实现的大模型框架。项目从 Tensor 和 CPU/CUDA 算子写起，支持小型 GPT 训练、GPT 和 Llama 架构的推理，以及通过 HTTP 流式生成文本。

## 项目结构

训练和推理共用 Tensor、算子和模型。

`ops/` 提供统一的算子入口，由 CPU 或 CUDA 后端执行计算；训练时由 `core/autograd/` 执行反向传播。

离线调用方通过 `Engine` 提交请求并逐轮取回结果。在线服务通过 `AsyncEngine` 让多个 HTTP 请求共享一个 `Engine`，由调度器连续组批。

```text
mini_infer/
├── include/mini_infer/  # Tensor、dtype、Scalar、Autograd、算子和网络模块的公开头文件
├── src/
│   ├── core/
│   │   ├── tensor/      # Tensor 存储所有权、元数据与内部校验
│   │   ├── autograd/    # 建图开关与反向引擎
│   │   └── runtime/     # 分配器、显存池、复制、设备同步与日志
│   ├── ops/             # 按类别组织算子入口、参数校验与反向节点
│   ├── backend/         # KernelTable 分发、CPU/CUDA 计算实现
│   ├── nn/
│   │   ├── modules/     # Module、网络组件与参数初始化
│   │   └── models/      # 模型构造与前向；layers/ 存放组合层
│   ├── inference/       # Engine、AsyncEngine、Worker、调度与分页 KV 管理
│   ├── server/          # HTTP 接入、健康检查与 SSE 文本流
│   ├── config/          # 推理配置和模型配置的加载与校验
│   ├── io/              # checkpoint 保存与加载
│   ├── tokenizer/       # 字节分词器、BPE 和 GPT-2 ByteLevel BPE
│   └── optim/           # SGD、Adam 的参数更新与优化器状态
├── benchmarks/          # 离线推理延迟、吞吐与 llama.cpp 对比
├── tests/               # CPU/CUDA 正确性测试与算子基准
├── examples/            # 推理配置、nanoGPT 训练与续写
├── 3rdparty/            # 基准使用的 ggml 和可选的 llama.cpp 工具
├── CMakeLists.txt       # C++17 库目标与构建选项
├── setup.ipynb          # Colab 构建、测试和 benchmark
└── README.md
```

## 构建与使用

从仓库根目录构建 `mini_infer` 库：

```sh
cmake -S . -B build/lib -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/lib --config Release --target mini_infer
```

### 启动在线服务

将 SmolLM2-135M-Instruct 的模型和分词器文件放在 `build/models/SmolLM2-135M-Instruct/`。示例配置使用 CUDA。也可以把 `--config` 换成已完成训练的 `examples/gpt.yaml`，用 CPU 启动小型 GPT。

```sh
cmake -S . -B build/server -DBUILD_SERVER=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/server --config Release --target mini_infer_server
```

Windows 使用 Visual Studio 构建时，在仓库根目录运行以下命令。

```powershell
.\build\server\src\server\Release\mini_infer_server.exe --config examples/smollm-server.yaml
```

Linux 使用 Ninja 或 Make 构建时运行 `./build/server/src/server/mini_infer_server --config examples/smollm-server.yaml`。

终端显示 `HEALTHY` 后，在另一个 PowerShell 窗口检查服务并发起一次续写。

```powershell
curl.exe -i http://127.0.0.1:8080/health
'{"prompt":"The capital of France is","max_new_token":16}' | curl.exe -N http://127.0.0.1:8080/generate -H "Content-Type: application/json" --data-binary "@-"
```

`POST /generate` 按原文续写 `prompt`，通过 SSE 发送 `text`，成功时发送 `done`，流内失败时发送 `error`。对话模型需要调用方按模型模板组织输入。

### 离线推理基准

无需启动 HTTP 服务。将 SmolLM2-135M-Instruct 的原始权重和配置放在 `build/models/SmolLM2-135M-Instruct/`。
主配置 `examples/smollm.yaml` 指定模型、设备和调度预算，`benchmark` 字段指向测试负载 `benchmarks/benchmark.yaml`。
示例使用 CUDA；仅跑 CPU 时将主配置的 `setting.device` 改为 `cpu`。相对路径以写下该路径的 YAML 所在目录为准。

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_INFERENCE_BENCHMARKS=ON
cmake --build build/bench --config Release --target latency throughput
./build/bench/benchmarks/latency --config examples/smollm.yaml
./build/bench/benchmarks/throughput --config examples/smollm.yaml
```

Visual Studio 构建的程序在 `build/bench/benchmarks/Release/`。先试跑可在负载文件中只保留 `latency: {decode: [8]}` 和 `repeat: 1` 两行，运行 `latency`。
完整配置测单序列 prefill、decode、e2e，以及固定批量和连续批处理。与 llama.cpp 对比时，另需同源 GGUF 和 `BUILD_LLAMA_BENCHMARKS=ON`。构建命令、指标和精度差异见文末的离线推理基准说明。

### 训练示例

用 Tiny Shakespeare 从零训练一个小型 GPT。

`train_gpt` 先从训练语料学习 BPE 分词规则，再训练模型预测下一个 token。

在仓库根目录运行（Windows / Visual Studio）：

```powershell
py -3 examples/nanogpt/prepare_shakespeare.py
cmake --build build/lib --config Release --target train_gpt
.\build\lib\Release\train_gpt.exe --config .\examples\gpt.yaml
```

Linux 用 `python3` 准备语料，启动命令为 `./build/lib/train_gpt --config examples/gpt.yaml`。

在 `examples/gpt.yaml` 里调整 `training.steps` 和 `setting.scheduler.max_batch_size`。

训练结束后，模型和分词器保存到 `model_spec.base_model.model_dir` 指定的 checkpoint 目录。

## 项目进度

| 完成状态 | 功能 / 组件 | 内容 |
| :---: | --- | --- |
| ☑ | Tensor 与设备运行时 | Tensor 存储、视图与 CPU/CUDA 设备迁移 |
| ☑ | 基础算子（Ops） | 逐元素运算、归约、矩阵乘、归一化与注意力 |
| ☑ | 训练链路 | 自动微分、优化器、小型 GPT 训练与 checkpoint 保存 |
| ☑ | GPT 续写 | 加载 checkpoint 和 BPE tokenizer，复用分页 KV 增量生成 |
| ☑ | 请求调度与 KV 管理 | 混合 prefill 和 decode，支持前缀复用与抢占恢复 |
| ☑ | 离线推理引擎 | Engine 驱动 Worker 与 Scheduler，支持请求取消和 EOS 停止 |
| ☑ | 在线推理 | 共享 Engine、健康检查、SSE 文本流与断连取消 |
| ☐ | 推理性能优化 | 测量延迟、吞吐和显存，再按瓶颈优化算子融合、量化与并行 |

## 参考链接

- [在线推理的配置、数据流和接口](docs/online-inference.md)
- [离线推理基准与 llama.cpp 对比](benchmarks/README.md)
- [SmolLM2 在线服务配置](examples/smollm-server.yaml)
- [nanoGPT 训练与续写](examples/nanogpt/README.md)
- [构建与测试](tests/README.md)
