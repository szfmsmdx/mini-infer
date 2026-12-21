# 网络模块

给出输入和输出维度，`Linear` 就会创建自己的参数：

```cpp
#include "mini_infer/nn/modules/linear.h"

mtensor::Linear projection(128, 256, /*bias=*/false);
auto y = projection(x);                  // [batch, 128] -> [batch, 256]
auto weights = projection.parameters();  // 一份 [256, 128] 的权重
```

按尺寸构造时，构造函数调用 `Linear::init()` 一次，创建并登记 weight 和可选的 bias。参数默认在 CPU 上，使用 FP32 并保存梯度。默认权重使用 `kaiming_uniform_`，取 `a = sqrt(5)` 和 `fan_in = in_features`，采样区间仍是 `±1 / sqrt(in_features)`；偏置默认为开启，初值为 0。可以用第四个参数指定设备。

[`mini_infer/nn/modules/weight_init.h`](../../../include/mini_infer/nn/modules/weight_init.h) 的 `normal_` 和 `uniform_` 接收分布参数。`kaiming_normal_` 和 `kaiming_uniform_` 则根据 `fan_in` 或 `fan_out` 及 Leaky ReLU 斜率计算采样尺度；斜率为 0 时对应 ReLU。它们原地填充主机 FP32 缓冲区，由层负责创建 Tensor。

`Module` 声明 `init()`，由各层的构造函数决定何时调用。`Linear(weight, bias)` 和 `Linear(weight)` 只登记传入的 Tensor，不重跑初始化，也不改变 `requires_grad`。

`Module::operator()` 调用虚函数 `forward`。[`Linear::forward`](linear.cpp) 计算 `x @ weight.T`，有偏置时再沿 batch 广播相加。CPU 和 CUDA 共用[同一组测试](../../../tests/modules/linear_test.cpp)。

## 参数与子模块

模块用 `register_parameter("weight", weight_)` 登记自己的参数。`Linear` 按 weight、bias 的顺序登记。组合层在创建子模块时调用 `register_module("q", ...)`，前向和遍历使用同一个子模块对象。

- `named_children()` 只返回直接子模块。走到 `Linear` 就没有下一层了；`weight` 是参数，不是子模块。
- `visit_module_tree(visit_fn, visited)` 先访问自身，再按登记顺序递归访问子模块。调用方传入空集合，同一模块只在首次遇到时调用 `visit_fn(module, registered_name, depth)`。起点的登记名默认为空、深度默认为 0。
- `parameters()` 先收集当前模块的参数，再按登记顺序递归收集子模块的参数，供优化器使用。返回的 Tensor 句柄共享原参数的数据和梯度，原地修改会影响下一次前向。
- `named_parameters()` 还会把子模块的登记名和参数名拼成完整路径。例如，第一层 decoder 的 Q 投影权重名为 `decoder_0.q.weight`。

`model.print(std::cout)` 按深度缩进，每个模块一行。根节点显示模块本身的名字（例如 `GPT`）；子节点同时显示登记名和模块名（例如 `q: Linear`）。打印逻辑由 `Module` 统一实现，不读取权重张量。

## RMSNorm

`RMSNorm(channels, eps, device)` 创建一份初值为 1 的 FP32 权重。`RMSNorm(weight, eps)` 仍可传入已有的一维权重，长度须等于输入最后一维。`forward(x)` 沿最后一维归一化。三种浮点 dtype 共用 RMSNorm 入口和反向节点。CPU 的逐行循环和 CUDA kernel 均以 FP32 中间量计算。[RMSNorm 实现](rmsnorm.cpp) · [测试说明](../../../tests/README.md#rmsnorm-测试)

## Embedding

[`Embedding(vocab_size, channels, device)`](embedding.cpp) 持有 `[vocab_size, channels]` 权重，前向复用 [`embedding()`](../../ops/embedding/embedding.cpp) 查表。

## 模型和组合层

`ModelConfig` 是 `GPTConfig` 和 `LlamaConfig` 的基类，定义词表大小、上下文长度等公共字段。模型独占自己的配置，`model.config()` 返回只读引用。

构造 `GPT` 时，`GPTConfig::validate()` 在分配权重前检查词表大小、RoPE 的头维度和 MLP 的扩展宽度。单独构造 `SimpleDecoderLayer` 时也会检查后两项。

`GPT` 依次登记 Embedding、各层 `SimpleDecoderLayer` 和最终的 RMSNorm。每层 decoder 的子模块共持有 8 份权重：两个 RMSNorm、Q/K/V、Attention 输出投影，以及 MLP 的 `expand` 和 `contract`（`C → 4C → C`）。词表输出投影复用 Embedding 权重，因此 `L` 层 GPT 共有 `8L + 2` 个参数张量。

Embedding、Q/K/V 和 `expand` 的初始权重服从均值为 0、标准差为 `0.02` 的正态分布。Attention 输出投影和 `contract` 的标准差为 `0.02 / sqrt(2 × L)`。各层按构造顺序共用一个由 `seed` 初始化的随机数生成器。

`GPT::forward(ModelInput)` 接收本轮 token 和 KV 块地址。每层 decoder 用 `packed_rope()` 按序列边界旋转 Q 和 K，再调用分页 Attention。RoPE 没有可训练参数。

## 保存和加载 checkpoint

`model.save(dir)` 把模型配置写入 `config.json`，把 `named_parameters()` 返回的权重按完整名称写入 `model.safetensors`。分词器由调用方另行保存。

`LoadModel(dir, device)` 读取配置，按 `model_type` 构造模型，再调用 `model->load_weights(dir / "model.safetensors")`。加载时按名称匹配，不依赖参数登记顺序。权重数量、名称、形状、dtype 和文件偏移都通过校验后，才会写入模型。

## 参考链接

- [GPT](../models/gpt.cpp)
- [SimpleDecoderLayer](../models/layers/simple_decoder_layer.cpp)
- [RoPE 实现](../../ops/position_embedding/rope.cpp)
- [权重初始化](weight_init.cpp)
- [模型保存与加载](../../io/model_loader.cpp)
- [权重校验与读写](../../io/weight_loader.cpp)
