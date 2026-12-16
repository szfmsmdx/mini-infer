# 测试

正确性测试在 `tests/CMakeLists.txt` 注册到 CTest。与 ggml 对比的性能程序由 `tests/benchmarks/CMakeLists.txt` 按需构建。

| 目录 | 内容 |
| --- | --- |
| `tensor/` | Tensor、布局、标量和 dtype |
| `tokenizer/` | 字节 tokenizer、BPE 和 GPT-2 ByteLevel BPE |
| `ops/` | 逐元素、激活、归约、矩阵乘和 Transformer 算子 |
| `modules/` | Module、Linear 和 RMSNorm |
| `init/` | 参数初始化 |
| `models/` | GPT 和 Llama 权重加载、离线 Engine、nanoGPT 续写 |
| `inference/` | Scheduler、分页 KV、GPT 增量前向与反向、AsyncEngine 和 HTTP 流式推理 |
| `autograd/` | CPU/CUDA 自动微分 |
| `optim/` | SGD、Adam 和训练回归 |
| `utils/` | 日志 |
| `precision/` | 算子精度样本、共享判定规则、PyTorch 对照脚本和测试依赖 |
| `benchmarks/` | 与 ggml 的性能对比 |

三个 benchmark 源文件共用 `tests/benchmarks/bench_common.h` 中的计时、均值、中位数、预热和交替采样函数，各程序通过自己的执行回调确定计时范围。

需要支持 C++17 的编译器和 CMake 3.18+。从仓库根目录运行：

```powershell
cmake -S . -B build/tests -DBUILD_TESTING=ON -DBUILD_SERVER=ON
cmake --build build/tests --config Release --parallel 2
ctest --test-dir build/tests -C Release --output-on-failure
```

首次配置时，`BUILD_SERVER` 默认沿用 `BUILD_TESTING`。在线测试在临时目录生成小型 GPT 权重和词表，监听 `127.0.0.1` 的空闲端口，无需下载模型或手动启动服务。启用 CUDA 后，CTest 还会注册 `online_inference_cuda_test`。

只跑推理和分词相关用例可用下列命令。配置时传入 `-DBUILD_SERVER=OFF` 会跳过在线测试，保留离线推理和分词测试。

```powershell
ctest --test-dir build/tests -C Release -R '^(online_inference|gpt_checkpoint|gpt_generate|gpt2_tokenizer|kv_cache|logger)_' --output-on-failure
```

## 测试覆盖

| 测试程序 | 覆盖内容 |
| --- | --- |
| `tokenizer_test` | 字节词表顺序、编解码往返和词表恢复 |
| `bpe_tokenizer_test` | 合并顺序、同频选对、片段边界和规则重建 |
| `gpt2_tokenizer_test` | ByteLevel 分词、合并优先级、前导空格、UTF-8、相邻特殊 token、SmolLM 逐位数字切分、保存与恢复、非法配置 |
| `online_inference_test` / `online_inference_cuda_test` | 并发请求分流、取消与停机、健康检查、SSE 文本与错误事件、跨 token 的 UTF-8、EOS、断连后继续服务、访问日志脱敏 |
| `transformer_cpu_test` / `transformer_cuda_test` | 重复 token 梯度、索引上下界、RoPE 正逆旋转、Decoder 维度与分页前向、极端 logits 的交叉熵和非连续输入 |
| `attention_cpu_test` / `attention_cuda_test` | FP64 前向参考、Q/K/V 梯度的中心差分、非连续输入和上游梯度、因果遮罩及输入版本检查 |
| `incremental_cpu_test` / `incremental_cuda_test` | 增量前向与完整序列对照、混合 prefill/decode、跨块和前缀共享、分页梯度对照及 GPT 的 Q/K/V 权重梯度 |
| `kv_cache_cpu_test` | 块分配与前缀复用、按请求 ID 提交结果、首次 decode 预留、队尾抢占与自抢占、恢复时重用 KV、超出池容量报错 |
| `reduction_precision_cpu_test` / `reduction_precision_cuda_test` | 三种浮点 dtype，普通和转置矩阵乘、全量和末维 sum/mean、两个轴的 softmax，含反向 |
| `paged_ops_precision_cpu_test` / `paged_ops_precision_cuda_test` | `packed_rope` 的输出与输入梯度、`paged_causal_attention` 的输出与 Q/K/V 梯度，均与 PyTorch FP64 参考比较 |
| `module_test` | 直接子模块、共享模块遍历去重、子树起始登记名和深度、参数顺序和打印；拒绝非法名、重名和空子模块后保留原登记 |
| `gpt_checkpoint_test` / `gpt_checkpoint_cuda_test` | GPT 和 Llama 配置与权重恢复、前向 logits、Worker 采样、离线 Engine 混合组批与取消、单轮 token 预算和有效上下文边界 |
| `gpt_generate_test` | nanoGPT 从最后一行 BF16 logits 采样、遇到 EOS 时停止、区分 prefill 失败和空输出 |
| `sqrt_cpu_test` / `sqrt_cuda_test` | sqrt、rsqrt 的 8 种输入 dtype、整数提升、跨步视图、特殊值、浮点梯度和原地修改检测；rsqrt 低精度反向失败样本、不同 stride 的输入与上游梯度、跨 block 长度和零维标量 |
| `exp_cpu_test` / `exp_cuda_test` | exp 的 8 种输入 dtype、转置视图、跨 block 长度，以及复用输出的反向和版本检查 |
| `log_cpu_test` / `log_cuda_test` | log 的 8 种输入 dtype、转置视图、负值和零的行为、三种浮点 dtype 的非连续输入反向与版本检查 |
| `activation_cpu_test` / `activation_cuda_test` | sigmoid 和 SiLU 的浮点前向、梯度和转置输入；sigmoid 极端梯度的 FP32 中间计算、不同 stride 的输入与上游梯度、零维标量；SiLU 负尾部、计算分支边界、特殊值、no-grad 和输入版本检查；5 种整数输入提升及 sigmoid 输出版本检查；Softmax 的 8 种 dtype、大 logits、转置输入、归约维度、梯度及 FP16 长行 |
| `rmsnorm_cpu_test` / `rmsnorm_cuda_test` | Module 前向、输入/权重梯度、梯度累加、no-grad、错误形状和原地修改检测 |
| `rmsnorm_precision_cpu_test` / `rmsnorm_precision_cuda_test` | 三种浮点 dtype、10 个固定案例的前向与两个梯度，按 Type D 分别验收，固定案例必须全部通过 |
| `rmsnorm_reference_test` | 手算案例与一至三维、单特征输入的中心差分，验证独立解析梯度 |
| `linear_cpu_test` / `linear_cuda_test` | 二维 FP32 输入，有无 bias 的前向与反向；逐元素检查原始参数梯度及 bias 的 batch 求和；检查构造时拒绝错误的权重或偏置形状 |
| `weight_init_test` | 固定 seed 下 Kaiming 均匀的 fan_in 边界及 Kaiming 正态的 fan_out 标准差 |
| `reduction_cpu_test` | sum 的 8 种 dtype、整数提升与回绕、非连续视图和端到端反向；max/min 的 8 种 dtype、维度、非连续视图、NaN 和并列极值反向 |
| `reduction_cuda_test` | sum 的 8 种 dtype、线程数边界、跨步循环、非连续视图和端到端反向；与 CPU 共用 max/min 用例 |
| `layout_cpu_test` | `permute` 的维度排列、共享存储、非法输入、反向梯度位置和端到端传播 |
| `scalar_test` | 标量转换与构造、零维判断、标量 Tensor 填充、full、共享存储及 SumNode 直接反向 |
| `autograd_cpu_test` | 梯度开关、元数据共享、直接反向公式、保护路径；端到端反向、共享分支、重复累加、三种浮点 dtype 与有限差分 |
| `logger_test` | 独立日志文件、追加写入、无效路径、控制台级别与耗时、重定向时保留 UTF-8 并去掉颜色控制码 |
| `tensor_cpu_test` | 构造、shape 查询、空对象与标量、共享拷贝、移动、索引视图与生命周期、clone、copy_、同设备 to、禁用 CUDA 时的迁移异常、填充、清零、打印和解码 |
| `elementwise_cpu_test` | `add()` / `sub()` / `mul()` / `div()` / `neg()` 的 Float32、整数回绕与除零边界、FP16/BF16、无穷与 NaN、零维标量与索引视图、输入不变、输出独立，以及空对象、shape、dtype 错误 |
| `dtype_encode_test` | FP16/BF16 编码、舍入、特殊值、所有非 NaN 编码往返，以及 16 位 Tensor 填充 |
| `autograd_cuda_test` | 跨设备双向及链式反向、建图开关、整数 dtype、非连续输入的节点连接 |
| `tensor_cuda_metadata_test` | CUDA 布局按值传参：8 维非连续输入、9 维拒绝、嵌套视图偏移、转置和零维标量 |
| `tensor_cuda_test` | CUDA 内存、构造、索引视图、所有权、clone、copy_、8 种 dtype 双向 to 与原始编码保留、迁移赋值和共享生命周期、标量/空对象迁移、填充、清零、打印及异常 |
| `elementwise_cuda_test` | 8 种 dtype 的 add/sub/mul/div/neg 与 CPU 结果逐字节对照；覆盖 stride 视图、标量、线程块边界、整数回绕与除零、FP16/BF16 特殊值及错误输入 |

`tensor_cpu_test` 和 `tensor_cuda_test` 还覆盖 `to(Dtype)` 的非连续视图、浮点双向转换、整数转 FP32 和零维标量。CPU 用例另检查半 ULP 舍入、反向、同 dtype 共享存储和不支持的转换。

`tensor_cuda_test` 检查显存块归还、复用及清缓存后的字节数和命中次数，并确认在用 Tensor 的值仍有效。纯 CPU 构建下，`tensor_cpu_test` 检查清缓存后显存池统计均为零。

## 优化器测试

`optimizer_cpu_test` / `optimizer_cuda_test` 共用 `optim/optimizer_test.cpp`，覆盖 SGD、momentum、Adam 偏差修正、每个参数独立计步、梯度缺失与清零、共享参数原地更新、版本检测、错误参数和梯度校验。两个优化器还分别训练 `y = 2*x1 - 3*x2 + 0.5` 的线性回归模型，检查最终参数和 loss。

`optimizer_precision_cpu_test` / `optimizer_precision_cuda_test` 导出五组各 10 步的 FP32 参数更新轨迹，由 `precision/compare_optimizer.py` 同时对照同设备 PyTorch 和 CPU FP64 独立公式。每个设备有 250 次逐元素比较，要求两个参考都满足 `rtol=1e-5`、`atol=1e-6`。用例包含非连续参数、零维标量、延迟出现的梯度、零梯度、默认和自定义 beta，以及原始存储边界检查。

```powershell
ctest --test-dir build/tests -C Release -R '^optimizer' --output-on-failure
```

报告保存到 `<构建目录>/tests/optimizer-cpu/` 和 `optimizer-cuda/`，包含 `traces.jsonl` 与 `report.json`。PyTorch 依赖沿用下面的精度测试环境。

模型和优化器都保存参数的共享 Tensor 句柄。

```cpp
#include "mini_infer/nn/modules/linear.h"
#include "mini_infer/optim/adam.h"

// x、target、weight、bias 已在选定设备上创建为 FP32 Tensor。
weight.requires_grad_(true);
bias.requires_grad_(true);
mtensor::Linear model(weight, bias);
mtensor::Adam optimizer({weight, bias}, 0.001f);

for (int step = 0; step < 500; ++step) {
    optimizer.zero_grad();
    auto error = model(x) - target;
    auto loss = (error * error).mean();
    loss.backward();
    optimizer.step();
}
```

SGD 的构造形式为 `SGD(parameters, learning_rate, momentum=0)`，Adam 为 `Adam(parameters, learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8)`。参数列表在构造时确定，参数须为非空、可写的 FP32 Tensor，相同设备上的重复起始地址会报错。非连续参数由现有 stride 算子和 `copy_()` 支持。优化器对象支持移动。

`step()` 在关闭建图的作用域内运行，先检查所有已存在梯度的 shape、dtype 和 device，再逐个更新参数及其状态。没有梯度的参数会跳过；已有零梯度的参数仍参与状态更新。`zero_grad()` 沿用 Tensor 的清零行为，保留已有梯度存储，动量和矩估计继续保存。

## 数值精度检查

CPU 和 CUDA 调用同一个 `precision/precision_gate.py`。`ENABLE_CUDA` 只控制 CUDA 构建和用例注册。先检查 shape、dtype、device；布局、广播、整数语义和版本检查仍由 C++ 单测覆盖。

| Type | 分类依据 | 判定 |
|---|---|---|
| A | 无舍入的数据复制、选择或位操作，如 neg、sum 反向 | 逐位一致；极值选择由 C++ 按值和 NaN 语义检查 |
| B | 单次正确舍入的基础算术，如 add、sub、mul | 有限值与目标 dtype 的正确舍入值相等，0 ULP |
| C | 不含归约的局部公式，如 div、exp、SiLU、RoPE | 每个元素的绝对误差都达标 |
| D | 累加、统计量或点积，如 matmul、softmax、RMSNorm、Attention | 每个输出的最大绝对误差、相对 RMS 都达标 |

按输出分别选型。例如 `exp` 前向是 C，反向是 B：用实际保存的低精度输出乘上游梯度，不能拿未舍入的指数值代替。新增算子时，在 `TYPES` 登记前向和各梯度，导出相同输入和上游梯度，调用 `evaluate(op, stage, actual, mathematical, baseline, dtype)`。新阶段未登记直接报错。确需改变默认容差时，在 `OVERRIDES` 按算子、dtype、阶段记录并说明依据。

- [算子侧的分类示例](../src/ops/README.md#新算子如何划分精度类型)

### 安装测试依赖

PyTorch 是测试依赖。`tests/precision/requirements-torch.txt` 声明 torch 依赖，实际版本由测试报告记录。已有可导入 torch 的 Python 环境可直接使用。以下示例使用 `build/torch-env`，Windows CPU 历史结果来自 Python 3.13.15 和 PyTorch 2.11.0+cpu。

Windows，在已配置 C++ 编译器和 CMake 的终端运行：

```powershell
python -m venv build/torch-env
build/torch-env/Scripts/python.exe -m pip install -r tests/precision/requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
cmake -S . -B build/tests -DBUILD_TESTING=ON
cmake --build build/tests --config Release --parallel 2
ctest --test-dir build/tests -C Release --output-on-failure
```

也可用 `uv pip install --python build/torch-env/Scripts/python.exe -r tests/precision/requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu` 安装依赖。

Linux / Colab 可用 `python3 -m venv build/torch-env` 创建环境，其中 Python 位于 `build/torch-env/bin/python`。GPU 对照需要支持 CUDA 且与驱动兼容的 torch。

CMake 优先使用 `build/torch-env`，也可通过 `-DPython3_EXECUTABLE=<python路径>` 指定。PyTorch 对照需要该环境能导入 `torch`。缺少 Python 时不会注册依赖解释器的对照脚本；逐元素精度测试保留 C++ 入口并返回跳过码。CUDA 测试能否运行还取决于可用设备和驱动。

运行算子精度对照和比较器自测（CUDA 构建把 `cpu` 换成 `cuda`，另查是否有跳过的用例）：

```sh
ctest --test-dir build/tests -C Release --no-tests=error -R '^(precision_cpu_test|(reduction|paged_ops|rmsnorm)_precision_cpu_test|torch_comparator_test|rmsnorm_reference_test)$' --output-on-failure
```

### 样本与判定规则

`precision_cpu_test` / `precision_cuda_test` 覆盖三种浮点 dtype 的 exp、log、sigmoid、SiLU、sqrt、rsqrt、neg、add、sub、mul、div。C++ 导出位编码，Python 重建 shape、stride、偏移和上游梯度。每组包含 513 个基础样本、确定性边界样本和 4,097 个固定种子随机样本。特殊值另测前向。**各组都不允许失败**，不按总体通过率放行。

以相同量化输入计算 FP64 参考。A/B/C 对照目标 dtype 的值，D 保留 FP64 参考。非预期 NaN、Inf 或无穷符号错误直接失败。A 的位检查还区分正负零；D 的常规样本要求结果和参考均有限。

C、D 的每项误差都使用 `E_ours ≤ max(基础上限, 2 × E_torch)`。两份误差相对于同一个数学参考计算。Torch 在同设备、同 dtype 上运行；非有限的 Torch 误差不扩大上限。

- C：逐元素基础上限为 `atol + rtol × abs(ref)`。
- D：最大绝对误差的基础上限为 `atol + rtol × max(abs(ref))`。相对 RMS 为 `RMS(actual - ref) / (RMS(ref) + 1e-8)`，基础上限为 `rtol`。

| dtype | 默认 rtol | 默认 atol |
|---|---:|---:|
| FP32 | 1.3e-6 | 1e-5 |
| FP16 | 1e-3 | 1e-5 |
| BF16 | 1.6e-2 | 1e-5 |

分页套件额外保留 FP64 稠密参考的逐元素回归：`atol=2e-6`，`rtol=2e-5`，低精度另加目标 dtype 的 `eps/2` 到 rtol。分页 GPT 集成用例只对照 FP64；分块 RoPE 和分页 Attention 另有同设备 Torch 基线。

在构建目录的 `tests/` 下查看 `torch-<device>`、`reductions-<device>`、`rmsnorm-<device>`、`paged-ops-<device>` 中的 `report.json`。先看 `accepted`，再按阶段检查失败下标或超限指标。逐元素报告还给出失败样本和分组信息。

### 历史结果（旧判定规则）

2026-11-20，Windows CPU、Python 3.13.15、PyTorch 2.11.0+cpu，双参考规则下：

| 分类 | 元素数 |
| --- | ---: |
| 数学参考通过 | 879,677 |
| 数学参考未通过，但 Torch 对齐通过 | 5,141 |
| 两种参考均未通过 | 0 |
| 合计 | 884,818 |

其中 333,318 次是前向和特殊值比较。SiLU 反向的 519 个失败由 FP32 运算顺序修复。改动和复现样本见[算子精度笔记](../note/code/算子精度问题.md)。

2026-11-29 本机后续 CPU 和 CUDA 回归使用 Python 3.11.5、PyTorch 2.8.0+cu126，每个设备 884,818 次比较均为零失败。`torch_comparator_test` 的 15 项自测也通过。

## RMSNorm 测试

```powershell
ctest --test-dir build/tests -C Release -R '^rmsnorm' --output-on-failure
```

| 测试 | 检查内容 |
| --- | --- |
| `rmsnorm_cpu_test`、`rmsnorm_cuda_test` | 手算的前向和梯度、层接口、累加、形状和原地修改 |
| `rmsnorm_precision_cpu_test`、`rmsnorm_precision_cuda_test` | 导出位编码，对照 FP64 解析公式和 `torch.nn.functional.rms_norm` 的实际梯度 |

10 个固定案例覆盖不同维数和 stride、单特征、零值、eps、大小输入及特征维长度 257。每种 dtype 都比较输出、输入梯度和权重梯度，每个输出的两项 Type D 指标必须同时通过。

旧规则下，FP16/BF16 改用 FP32 中间量后，CPU 和 CUDA 各 5,166 次比较均通过。报告位于 `<构建目录>/tests/rmsnorm-cpu/` 和 `rmsnorm-cuda/`。[失败样本与修复](../note/code/算子精度问题.md#8-补测-rmsnorm基础算子全过组合仍可能出错)

## 布局、迁移和梯度

| 测试 | 重点 |
| --- | --- |
| `tensor_cuda_test` | 八种 dtype 双向迁移、位编码保留、空对象和标量、共享存储生命周期 |
| `autograd_cpu_test`、`autograd_cuda_test` | 视图反向、梯度清零与累加、写入版本、更新参数后重新前向 |
| `reduction_cpu_test`、`reduction_cuda_test` | 全元素和按维度归约、广播前向和双边梯度、非连续输入 |
| `layout_cpu_test` | 形状、stride、视图共享和布局反向 |

只跑其中一组，例如 Tensor：

```powershell
ctest --test-dir build/tests -C Release -R "^tensor_cpu_test$" --output-on-failure
```

CMake 检测到 Toolkit >= 12.4 和可用 CUDA 编译器时设置 `ENABLE_CUDA`，否则构建 CPU 版。更换工具链时用新构建目录重新检测。GPU 或驱动不可用时跳过 CUDA 测试。

CTest 从构建目录下的 `tests/` 运行正确性测试。默认 Logger 首次写日志时才在进程工作目录打开 `.log`。

在有 CUDA Toolkit 和 GPU 的 Colab 环境，从已同步最新源码的仓库根目录运行：

```bash
bash ./test.sh
```

Windows + RTX 4060 可在 VS Code 的 Git Bash 终端运行同一命令。脚本默认使用 CUDA 架构 `80` 并保留 PTX，适用于 Ampere 及更新 GPU。CMake 从环境选择编译器，生成器可通过 `CMAKE_GENERATOR` 指定。Windows CUDA 构建需要 Toolkit 和受支持的 MSVC C++ 工具链。本机使用被 Git 忽略的 `cmake/windows-cuda.cmake`，从 `CUDA_PATH` 读取 VS 集成文件，补齐未注册的 CUDA toolset。CMake 在该文件存在时自动加载。

其他 GPU 可在运行前指定架构，例如 `CUDA_ARCH=80 bash ./test.sh`。也可以手动执行下面的 CMake/CTest 命令：

```bash
cmake -S . -B build/tests -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/tests --config Release --parallel 2
ctest --test-dir build/tests -C Release --output-on-failure
```

上面的 `89` 对应 Colab L4 和 RTX 4060；其他 GPU 应改成其对应架构。

VS Code 安装 C/C++ 与 CMake Tools 后运行 `CMake: Configure`，由 CMake Tools 提供实际编译器、include 和宏定义；`.vscode/` 不保存机器绝对路径。未安装完整 Toolkit 时，可选的 `build/cuda-headers-12.4/include` 仅供本地补全，不参与 CUDA 构建。首次配置如需选择 Kit，Windows CUDA 开发选择 Visual Studio x64。

## Matmul 正确性与 CPU 性能对比

`matmul_cpu_test` 和 `matmul_cuda_test` 共用二维 matmul 用例。前向覆盖 8 种 dtype、非连续输入、低精度累加和整数回绕；CUDA 用例还覆盖输出元素数超过一个 block 的线程数。

反向用例对 FP32、FP16、BF16 分别运行 `Y = X @ W.T`：X 为 [2,3]，原始权重 W 为 [4,3]，传入非均匀的上游梯度 G [2,4]。测试逐元素核对叶子梯度 `dX = G @ W` 和 `dW = G.T @ X`，并检查 shape、dtype、device。

性能测试单独构建，唯一对照是 llama.cpp 的 ggml CPU 后端。

```sh
cmake -S . -B build/bench -DBUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/bench --config Release --target matmul_cpu_bench
```

运行 `build/bench/tests/benchmarks/matmul_cpu_bench`。Visual Studio 生成器的可执行文件在该目录下的 `Release/` 中。

### 依赖版本

`3rdparty/CMakeLists.txt` 中的 `LLAMA_CPP_REVISION` 是 llama.cpp 的版本锁定。开启 benchmark 时，CMake 从该 commit 下载源码归档并构建其中的 ggml。已有同版本源码时，可传入 `-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=<目录>`。更新版本时，在同一次变更里更新 commit、验证构建并重跑性能对比。

### 用例尺寸

当前程序运行快速组。FP32，固定 `K=N=1024`，取 `M=1/32/128`，分别测行主序 B 和转置权重。该组用于检查 benchmark 能运行和输出一致。

模型层尺寸组用于评估 FP32 kernel 优化，目前已在 CUDA benchmark 提供。形状按 `A[M,K] × B[K,N]` 记录，保持两侧各自的 dtype 和执行配置后再比较不同 M。

| M | K | N | 覆盖场景 |
|---:|---:|---:|---|
| 1、2、4、8 | 4096 | 4096 | 单行 decode 到小批 decode |
| 32、128、512 | 4096 | 4096 | 多行输入，观察权重复用随 M 的变化 |
| 1、32、512 | 4096 | 14336 | FFN 上投影 |
| 1、32、512 | 14336 | 4096 | FFN 下投影 |

模型层尺寸组以转置权重为主。评估行主序快路径或 tiling 时，另测同形状的行主序 B，并单独报告结果。

### 计时与报告

mini-infer 当前串行计算。ggml 使用算子 API 的上游默认线程配置 `GGML_DEFAULT_N_THREADS`，锁定版本为 4。基准输出会打印两侧的线程配置。

每组先预热 3 次并校验输出，再交替测量两侧各 10 次。报告均值、中位数和按均值计算的 GFLOP/s。预分配和建图在计时外。行主序 B 需要 ggml 在图中转置并连续化，转换计入耗时。转置权重可直接传给 ggml。两种布局的结果分别解释。

性能报告记录两侧版本、硬件、编译选项、线程数、dtype、M/K/N、布局及计时范围。

## CUDA matmul 性能对比

在 Colab GPU runtime 按顺序运行 `setup.ipynb`。CMake 单元格根据 GPU 计算能力选择 CUDA 架构，在 `build/cuda-colab` 一次构建 Release 版测试和 benchmark。接下来的 CTest 和 CUDA perf 单元格分别运行已构建的程序。

默认测 `M=1/32/128, K=N=1024`。在最后一个单元格的命令末尾加 `--model`，可运行表中的 13 个模型层尺寸。当前单 block 路径跑大尺寸耗时较长。

两侧在同一张 GPU 上使用相同的 FP32 输入和 `weight.T` 布局。ggml 运行单个 `ggml_mul_mat` 节点，采用 llama.cpp 的默认 CUDA Graph 配置和 kernel 分发。预分配、上传和输出核对在计时外。预热 3 次后，两侧交替测量各 10 次，计时包含提交和等待 GPU 完成，输出均值、中位数、GFLOP/s 和耗时比。

## FP32 前向完整调用对比

`ops_cpu_bench` 和 `ops_cuda_bench` 共用 `ops_bench.cpp`，覆盖 FP32 的 17 组前向接口。默认输入形状为 [1,1024]、[32,1024] 和 [128,1024]，每个设备共 51 组结果。matmul 和 Linear 的权重为 [1024,1024]，Linear 带偏置，RMSNorm 带权重。

| mini-infer 接口 | ggml 对应计算 |
| --- | --- |
| add、sub、mul、div、neg | 同名算子 |
| sqrt、exp、sigmoid、silu | 同名算子 |
| rsqrt | 全 1 Tensor 除以 sqrt(x) |
| sum_all、sum_last | sum、sum_rows |
| mean_all、mean_last | 展平后 mean、按行 mean |
| matmul | mul_mat，权重 K 维连续 |
| Linear | mul_mat 后广播加 bias |
| RMSNorm | rms_norm 后广播乘 weight |

计时覆盖两端的一次完整前向调用，包括输出和临时存储分配、ggml 图构建、计算、等待完成及临时对象释放。mini-infer 在 `NogradNode` 下运行。输入、权重、上传、后端初始化和 Linear 对象创建均在计时外。ggml 每次调用重新创建输出 context、图和输出 buffer，后端在整个程序中复用，并保留上游默认的优化和缓存行为。

CPU 的 mini-infer 使用当前单线程实现，ggml 默认线程配置为 4，可用 `--ggml-threads` 指定。两边先用同一输入校验输出，再预热并交替计时，最后重新校验输出。校验同时检查形状、dtype、元素数和有限值，误差要求为 `abs(actual-reference) <= 2e-4 + 2e-5*abs(reference)`。校验失败时程序返回失败。ggml 后端不支持的计算会输出 `unsupported_ggml`，耗时字段留空。

```powershell
cmake -S . -B build/ops-bench -DBUILD_BENCHMARKS=ON -DBUILD_CUDA_BENCHMARKS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/ops-bench --config Release --target ops_cpu_bench ops_cuda_bench --parallel 4
build/ops-bench/tests/benchmarks/Release/ops_cpu_bench.exe --samples 20 --warmups 5 | Set-Content -Encoding UTF8 build/ops-bench/ops-cpu.csv
build/ops-bench/tests/benchmarks/Release/ops_cuda_bench.exe --samples 20 --warmups 5 | Set-Content -Encoding UTF8 build/ops-bench/ops-cuda.csv
```

CPU 单独构建时使用 `-DBUILD_CUDA_BENCHMARKS=OFF` 并仅指定 `ops_cpu_bench` 目标。Linux 单配置构建使用 `-DCMAKE_BUILD_TYPE=Release`，程序位于构建目录的 `tests/benchmarks/`。

可用 `--op rmsnorm --rows 32 --cols 4096` 单独运行指定算子和形状。其余算子名称见 CSV 的 `op` 字段，默认 `--op all`、3 次预热、10 次采样。`--cols` 同时指定矩阵乘的 K 和 N。

CSV 开头以 `#` 记录计时范围、版本、构建配置、编译器、线程或 GPU 信息。数据行包含均值、中位数、最大绝对误差和 `mini_over_ggml`。这个比值是 mini-infer 耗时除以 ggml 耗时，大于 1 表示 mini-infer 用时更多。

## 待办

- [ ] 增加内存分配、设备复制的故障注入和泄漏检查。
