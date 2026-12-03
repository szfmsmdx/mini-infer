# 训练和加载 BPE GPT

`train_gpt` 用 Tiny Shakespeare 从零训练两层 GPT。模型用 RoPE、因果注意力、RMSNorm 和 SiLU，词嵌入与输出投影共享权重。[GPT](../../src/nn/models/gpt.cpp) · [SimpleDecoderLayer](../../src/nn/models/layers/simple_decoder_layer.cpp) · [RoPE](../../src/ops/position_embedding/rope.cpp)

## 构建与运行

从仓库根目录运行以下 PowerShell 命令。CMake 检测到 CUDA Toolkit 12.4 或更新版本及可用的 CUDA 编译器后，两个目标均可使用 GPU。

```powershell
python examples/nanogpt/prepare_shakespeare.py
cmake -S . -B build/gpt -DBUILD_TESTING=OFF
cmake --build build/gpt --config Release --target train_gpt chat_gpt
.\build\gpt\Release\train_gpt.exe --config .\examples\gpt2.json
.\build\gpt\Release\chat_gpt.exe --config .\examples\gpt2.json
```

两个程序默认从当前目录打开 [examples/gpt2.json](../gpt2.json)。其中 `model.model_dir` 是训练的保存目录，也是续写的加载路径。`training` 指定语料、日志、步数和 batch size；示例配置为 20000 步，每步 4 条序列。`tokenizer.target_vocab_size` 指定 BPE 训练目标，模型使用最终学到的词表大小。续写只需读取 `model_dir` 和设备，架构与 tokenizer 从 checkpoint 恢复。

用 `--config <路径>` 选择 JSON 文件，省略时使用默认配置。路径含空格时用双引号括起来。JSON 内的相对路径以该文件所在目录为基准。`model.device` 可取 `cpu`、`cuda` 或 `auto`；`auto` 在 CUDA 构建中选择 CUDA，在 CPU 构建中选择 CPU。

## 训练输出

示例配置把以下文件写入 `build/gpt-bpe-run/`。

| 文件 | 内容 |
| --- | --- |
| `train_gpt.log` | 每步 loss 和耗时，定期输出固定窗口上的训练和验证 loss |
| `gpt_final/model/` | 二进制权重 |
| `gpt_final/tokenizer/` | 分词器配置和按学习顺序保存的 BPE 合并规则 |
| `gpt_final/config/` | `model-<id>.json` 保存模型架构和按权重写入顺序排列的 `parameters`（名称、形状、dtype）。`manifest.json` 记录四个数据文件的 SHA-256 |

文件名中的编号对应同一次保存。最后一次评估后才保存；模型、tokenizer 和配置用于恢复续写，文件中没有 Adam 状态、训练步数或窗口采样器状态。写完所有数据文件后才替换清单；加载时先核对摘要，再用本次保存的配置、分词器和权重恢复模型。

语料按字节切分，前 90% 用于训练，后 10% 用于验证。BPE 只在训练段学习合并规则，示例目标词表为 2048，再用同一词表分别编码两段。示例上下文窗口为 32 个 token，可在 `model.context_length` 中调整。

## 加载与续写

`model_dir` 也可以指向已有的 MIGPT02 文件。例如，要用之前训练 2 万步的权重续写，把它设为 `../build/gpt-bpe-20k/gpt_final.bin`。更早的 MIGPT01 字节词表文件需用对应旧版程序加载。训练时该字段应指向输出目录。

每次生成取最近一个上下文窗口做完整前向，用末位 logits 采样一个 token，连续生成 160 个 token。默认进入交互模式，可输入英文提示词，输入 `/quit` 退出。如需单次续写，在 JSON 顶层添加 `"prompt": "ROMEO:"`，再用同一条 `chat_gpt --config` 命令启动。

Linux 的单配置构建使用 `-DCMAKE_BUILD_TYPE=Release`，可执行文件位于 `build/gpt/`。
