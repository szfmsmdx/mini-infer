# 训练和加载 BPE GPT

`train_gpt` 用 Tiny Shakespeare 从零训练两层 GPT。模型用 RoPE、因果注意力、RMSNorm 和 SiLU，词嵌入与输出投影共享权重。

## 构建与运行

从仓库根目录运行以下 PowerShell 命令。CMake 检测到 CUDA Toolkit 12.4 或更新版本及可用的 CUDA 编译器后，两个目标均可使用 GPU。

```powershell
python examples/nanogpt/prepare_shakespeare.py
cmake -S . -B build/gpt -DBUILD_TESTING=OFF
cmake --build build/gpt --config Release --target train_gpt chat_gpt
.\build\gpt\Release\train_gpt.exe --config .\examples\gpt.yaml
.\build\gpt\Release\chat_gpt.exe --config .\examples\gpt.yaml
```

两个程序默认从当前工作目录打开 `examples/gpt.yaml`。用 `--config <路径>` 选择配置，路径含空格时用双引号括起来。配置里的相对路径以该文件所在目录为基准。`setting.device` 可取 `cpu` 或 `cuda`。

`training` 指定语料、日志和步数，`setting.scheduler.max_batch_size` 指定训练每步的序列数。示例配置训练 20000 步，每步 4 条序列。BPE 训练目标默认取 `model_spec.base_model.vocab_size`，也可用 `tokenizer.target_vocab_size` 指定。

## 训练输出

示例配置把以下文件写入 `build/gpt-bpe-run/`。

| 文件 | 内容 |
| --- | --- |
| `train_gpt.log` | 每步 loss 和耗时，定期输出固定窗口上的训练和验证 loss |
| `gpt_final/config.json` | GPT 架构、上下文长度和实际词表大小 |
| `gpt_final/model.safetensors` | 按参数名保存的模型权重 |
| `gpt_final/tokenizer_config.json` | 分词器类型、预分词方式和按学习顺序保存的 BPE 合并规则 |

最后一次评估后，`train_gpt` 先保存模型，再把分词器写入同一个目录。保存内容可用于续写，不包含 Adam 状态、训练步数或窗口采样器状态。

语料按字节切分，前 90% 用于训练，后 10% 用于验证。BPE 只在训练段学习合并规则，示例目标词表为 2048，再用同一词表分别编码两段。示例上下文窗口为 32 个 token，可在 `model_spec.base_model.context_length` 中调整。训练为 batch 内每条等长序列分配自己的 KV 块，通过 `GPT::forward(ModelInput)` 计算 logits，再反传交叉熵损失。

## 加载与续写

`model_spec.base_model.model_dir` 是训练的保存目录，也是 `chat_gpt` 和 HTTP Server 加载模型的目录。两者默认从该目录加载分词器，也可用 `model_spec.base_model.tokenizer_dir` 单独指定。分词器的词表大小必须与模型配置一致。

`chat_gpt` 先对当前窗口做 prefill，之后每轮 decode 只输入上一个采样 token，复用已有的分页 KV。窗口写满后，从最新窗口重新 prefill。窗口长度默认取模型上下文长度，设置 `setting.max_seq_len` 后取两者的较小值。示例配置用 `setting.generation.max_new_token` 将每次续写限制为 16 个 token。

`setting.scheduler.max_batched_tokens` 限制单轮输入 token 数，示例值为 64。`setting.scheduler.block_manager.block_size` 指定每个 KV 块的 token 数。示例按窗口长度分配 KV 块，HTTP Server 的 Engine 则按同层的 `kv_cache_ratio` 计算 KV 内存预算。

默认进入交互模式，可输入英文提示词，输入 `/quit` 退出。如需单次续写，在 YAML 顶层添加 `prompt: "ROMEO:"`，再用同一条 `chat_gpt --config` 命令启动。

Linux 的单配置构建使用 `-DCMAKE_BUILD_TYPE=Release`，可执行文件位于 `build/gpt/`。

## 参考链接

- [默认 YAML 配置](../gpt.yaml)
- [分页续写循环](gpt_generate.h)
- [在线推理](../../docs/online-inference.md)
- [GPT](../../src/nn/models/gpt.cpp)
- [SimpleDecoderLayer](../../src/nn/models/layers/simple_decoder_layer.cpp)
- [RoPE](../../src/ops/position_embedding/rope.cpp)
