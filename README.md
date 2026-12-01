# mini_infer

`mini_infer` 是一个用 C++17 从零实现的大模型框架。项目从 Tensor 和 CPU/CUDA 算子写起，用小型 GPT 串起自动微分、模型训练、checkpoint 保存和加载续写。

## 项目结构

训练和推理共用 Tensor、算子和模型。

`ops/` 提供统一的算子入口，由 CPU 或 CUDA 后端执行计算；训练时由 `autograd/` 执行反向传播。

推理引擎负责请求调度和 KV 缓存管理，不依赖训练示例。

```text
mini_infer/
├── include/mini_infer/  # Tensor、dtype、Scalar、Autograd、算子和网络模块的公开头文件
├── src/
│   ├── tensor/          # Tensor 存储所有权、元数据与内部校验
│   ├── ops/             # 按类别组织算子入口、参数校验与反向节点
│   ├── modules/         # Module 和持有权重的组件：Linear、RMSNorm、Embedding
│   ├── init/            # 参数初始化所用的随机采样
│   ├── config/          # 模型配置识别与校验
│   ├── io/              # checkpoint 保存与加载
│   ├── models/          # 模型构造与前向
│   │   └── layers/      # 组合模块实现模型层，如 SimpleDecoderLayer
│   ├── tokenizer/       # 字节 tokenizer 和 BPE
│   ├── optim/           # SGD、Adam 的参数更新与优化器状态
│   ├── autograd/        # 建图开关与反向引擎
│   ├── backend/         # KernelTable 分发、CPU/CUDA 计算实现
│   ├── runtime/         # 分配器、显存池、复制和设备同步
│   └── utils/           # 日志
├── tests/               # CPU/CUDA 正确性测试与独立 benchmark
├── examples/nanogpt/    # BPE GPT 的训练、续写和语料准备
├── 3rdparty/            # benchmark 使用的 ggml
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

### 训练示例

用 Tiny Shakespeare 从零训练一个小型 GPT。

`train_gpt` 先从训练语料学习 BPE 分词规则，再训练模型预测下一个 token。

在仓库根目录运行（Windows / Visual Studio）：

```powershell
py -3 examples/nanogpt/prepare_shakespeare.py
cmake --build build/lib --config Release --target train_gpt
.\build\lib\Release\train_gpt.exe --config .\examples\gpt2.json
```

Linux 用 `python3` 准备语料，启动命令为 `./build/lib/train_gpt --config examples/gpt2.json`。

在 `examples/gpt2.json` 里调整 `training.steps` 和 `training.batch_size`。

训练结束后，模型和分词器保存到 `model.model_dir` 指定的 checkpoint 目录。

## 项目进度

| 完成状态 | 功能 / 组件 | 内容 |
| :---: | --- | --- |
| ☑ | Tensor 与设备运行时 | Tensor 存储、视图与 CPU/CUDA 设备迁移 |
| ☑ | 基础算子（Ops） | 逐元素运算、归约、矩阵乘、归一化与注意力 |
| ☑ | 训练链路 | 自动微分、优化器、小型 GPT 训练与 checkpoint 保存 |
| ☑ | GPT 续写 | 加载 checkpoint 和 BPE tokenizer，通过完整前向生成文本 |
| ☐ | 离线推理引擎 | 增量推理、KV cache 与连续批处理 |
| ☐ | 在线推理 | HTTP 流式接口，复用同一个推理引擎 |
| ☐ | 推理性能优化 | 测量延迟、吞吐和显存，再按瓶颈优化算子融合、量化与并行 |
