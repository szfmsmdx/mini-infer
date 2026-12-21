# 用 Tiny Shakespeare 微调 SmolLM2

`train_gpt` 加载 SmolLM2-135M-Instruct 的预训练权重和分词器，用 Tiny Shakespeare 原文预测下一个 token。`chat_gpt` 按分词器的对话模板处理多轮消息。

```text
examples/gpt.yaml
  ├─ model_spec.base_model.model_dir → SmolLM2 权重、配置和分词器
  ├─ training.corpus                → Tiny Shakespeare
  └─ training.output_dir            ← 微调后的权重、配置和分词器
```

## 准备模型和语料

从文末的 SmolLM2 文件列表下载 `config.json`、`model.safetensors`、`tokenizer.json` 和 `tokenizer_config.json`，放到 `build/models/SmolLM2-135M-Instruct/`。如有 `generation_config.json`，采样时会读取其中的 EOS 设置。

从仓库根目录执行以下命令（PowerShell / Visual Studio）。示例默认使用 CUDA；仅构建 CPU 版时，先把 `examples/gpt.yaml` 中的 `setting.device` 改为 `cpu`。

```powershell
python examples/nanogpt/prepare_shakespeare.py
cmake -S . -B build/gpt -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/gpt --config Release --target train_gpt chat_gpt
.\build\gpt\Release\train_gpt.exe --config .\examples\gpt.yaml
```

Linux 用 `python3` 准备语料。使用 Ninja 或 Make 时，两个程序位于 `build/gpt/`。省略 `--config` 时，程序从当前工作目录读取 `examples/gpt.yaml`。配置中的相对路径以 YAML 所在目录为准。

## 微调与保存

`train_gpt` 按 checkpoint 的原始精度加载模型，再把参数转为 FP32，用 Adam 更新。语料编码后按 token 数切分，前 90% 用于训练，后 10% 用于验证。

默认训练 10 步，学习率为 `0.00001`。每步随机取一段连续的 33 个 token，前 32 个作为输入，后 32 个作为目标。用 `training.sequence_length` 调整输入长度，用 `setting.scheduler.max_batch_size` 调整每步的序列数。

- `build/smollm-run/train_gpt.log` 记录每步的 loss 和耗时。训练前、每 200 步和最后一步会评估训练集和验证集。
- `build/smollm-run/checkpoint/` 保存配置、FP32 权重和两个分词器文件，不包含 Adam 状态或训练进度。输出目录不能与源模型或分词器目录相同。

## 使用微调后的模型对话

**直接运行 `chat_gpt` 仍会加载原模型。** 它读取 `model_spec.base_model.model_dir`，不会自动切换到 `training.output_dir`。

将 `examples/gpt.yaml` 复制为同目录的 `gpt-chat.yaml`，只修改副本中的模型路径：

```yaml
model_spec:
  base_model:
    model_dir: "../build/smollm-run/checkpoint"
```

```powershell
.\build\gpt\Release\chat_gpt.exe --config .\examples\gpt-chat.yaml
```

输入消息开始对话，输入 `/quit` 退出。也可在 YAML 顶层设置 `prompt`，生成一次后退出。示例上下文上限为 512 个 token，每轮最多生成 64 个 token。历史过长时，程序从最早的完整问答开始移除，再重新渲染模板。

## 参考链接

- [SmolLM2-135M-Instruct 文件列表](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/main)
- [默认 YAML 配置](../gpt.yaml)
- [微调入口](train_gpt.cpp)
- [对话入口](chat_gpt.cpp)
- [分页生成循环](gpt_generate.h)
- [Llama 前向](../../src/nn/models/llama.cpp)
- [在线推理](../../docs/online-inference.md)
