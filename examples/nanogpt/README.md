# 训练和加载 BPE GPT

`train_gpt` 用 Tiny Shakespeare 从零训练两层 GPT。模型用 RoPE、因果注意力、RMSNorm 和 SiLU，词嵌入与输出投影共享权重。[GPT](../../src/nn/models/gpt.cpp) · [SimpleDecoderLayer](../../src/nn/models/layers/simple_decoder_layer.cpp) · [RoPE](../../src/ops/position_embedding/rope.cpp)

## 构建与运行

从仓库根目录运行以下 PowerShell 命令。CMake 检测到 CUDA Toolkit 12.4 或更新版本及可用的 CUDA 编译器后，两个目标均可使用 GPU。

```powershell
python examples/nanogpt/prepare_shakespeare.py
cmake -S . -B build/gpt -DBUILD_TESTING=OFF
cmake --build build/gpt --config Release --target train_gpt chat_gpt
.\build\gpt\Release\train_gpt.exe --config .\examples\gpt.yaml
.\build\gpt\Release\chat_gpt.exe --config .\examples\gpt.yaml
```

两个程序默认从当前工作目录打开 `examples/gpt.yaml`。`model_spec.base_model.model_dir` 是训练的保存目录和续写的加载路径。`training` 指定语料、日志和步数，`setting.scheduler.batch_size` 指定训练每步的序列数。示例配置训练 20000 步，每步 4 条序列。BPE 训练目标默认取 `model_spec.base_model.vocab_size`，也可用 `tokenizer.target_vocab_size` 指定。续写从 checkpoint 恢复模型架构与 tokenizer。

用 `--config <路径>` 选择配置，路径含空格时用双引号括起来。配置里的相对路径以该文件所在目录为基准。YAML 的 `setting.device` 可取 `cpu` 或 `cuda`。也可以显式使用旧版 `examples/gpt2.json`，其中 `model.device: auto` 按构建是否启用 CUDA 选设备。

## 训练输出

示例配置把以下文件写入 `build/gpt-bpe-run/`。

| 文件 | 内容 |
| --- | --- |
| `train_gpt.log` | 每步 loss 和耗时，定期输出固定窗口上的训练和验证 loss |
| `gpt_final/model/` | 二进制权重 |
| `gpt_final/tokenizer/` | 分词器配置和按学习顺序保存的 BPE 合并规则 |
| `gpt_final/config/` | `model-<id>.json` 保存模型架构和按权重写入顺序排列的 `parameters`（名称、形状、dtype）。`manifest.json` 记录四个数据文件的 SHA-256 |

文件名中的编号对应同一次保存。最后一次评估后才保存；模型、tokenizer 和配置用于恢复续写，文件中没有 Adam 状态、训练步数或窗口采样器状态。写完所有数据文件后才替换清单；加载时先核对摘要，再用本次保存的配置、分词器和权重恢复模型。

语料按字节切分，前 90% 用于训练，后 10% 用于验证。BPE 只在训练段学习合并规则，示例目标词表为 2048，再用同一词表分别编码两段。示例上下文窗口为 32 个 token，可在 `model_spec.base_model.context_length` 中调整。训练为 batch 内每条等长序列分配自己的 KV 块，通过 `GPT::forward(ModelInput)` 计算 logits，再反传交叉熵损失。

## 加载与续写

`model_dir` 也可以指向已有的 MIGPT02 文件。例如，要用之前训练 2 万步的权重续写，把它设为 `../build/gpt-bpe-20k/gpt_final.bin`。更早的 MIGPT01 字节词表文件需用对应旧版程序加载。训练时该字段应指向输出目录。

续写先对当前窗口做 prefill，之后每轮 decode 只输入上一个采样 token，并复用已有的分页 KV。窗口写满后，从最新窗口重新 prefill。窗口长度取 `setting.scheduler.max_seq_len` 与模型上下文长度的较小值，生成上限由 `setting.generation.max_new_token` 指定，默认 YAML 示例为 16 个 token。

默认进入交互模式，可输入英文提示词，输入 `/quit` 退出。如需单次续写，在 YAML 顶层添加 `prompt: "ROMEO:"`，再用同一条 `chat_gpt --config` 命令启动。

Linux 的单配置构建使用 `-DCMAKE_BUILD_TYPE=Release`，可执行文件位于 `build/gpt/`。

## 参考链接

- [默认 YAML 配置](../gpt.yaml)
- [兼容的 JSON 配置](../gpt2.json)
- [分页续写循环](gpt_generate.h)
