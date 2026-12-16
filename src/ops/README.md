# 算子设计与待办

算子入口检查输入、分配输出、选择 CPU 或 CUDA，并在启用建图时记录反向节点。后端按 dtype 和 stride 读取 Tensor 数据。

## 文件结构

| 目录 | 内容 |
| --- | --- |
| `elementwise/` | 四则运算、开方、指数、对数 |
| `activation/` | Sigmoid、SiLU、Softmax |
| `matmul/`、`reduction/`、`norm/` | 矩阵乘、归约、RMSNorm |
| `attention/`、`embedding/`、`loss_fn/`、`position_embedding/` | 因果注意力、词嵌入、交叉熵、RoPE |
| `copy/`、`fill/`、`layout/` | 存储复制、设备和 dtype 转换、填充与视图 |
| `common/` | 输入校验、广播与注意力形状检查；stride 索引见 `src/backend/cpu/` 和 `src/backend/cuda/` |

算子入口和反向节点按类别放在 `src/ops/`，计算实现放在 `src/backend/cpu/` 和 `src/backend/cuda/`。同一设备上的前后向放在同一个实现文件，例如 `elementwise.cpp` 和 `elementwise.cu`。

RoPE 的公开声明在 [`mini_infer/ops/position_embedding.h`](../../include/mini_infer/ops/position_embedding.h)。

## 接口与结果所有权

| 公共步骤 | 位置 | 调用范围 |
| --- | --- | --- |
| 连续布局 | `src/core/tensor/tensor.cpp`、`layout/layout.cpp` | Tensor 构造和 reshape |
| `PrepareBinaryInputs()` | `elementwise/elementwise.cpp` | add、sub、mul、div 的检查和广播准备 |
| `Tensor::MakeView()` | `src/core/tensor/tensor.cpp` | 视图操作的共享存储、独立梯度元数据和元素偏移校验 |
| `GetAllocator()`、`CopyBytes()` | `src/core/runtime/memory.*` | 分配数据、绑定释放器、复制连续字节 |
| `ForEachOffset()` | `src/backend/cpu/cpu_iteration.h` | CPU 逐元素算子和 dtype 转换的 stride 遍历 |
| `LaunchUnary()`、`LaunchBackward()` | `src/backend/cuda/cuda_unary.cuh` | 一元算子的 CUDA 启动参数和 stride 准备 |

视图的形状推导、参数检查和 Node 状态保存仍由对应操作完成。CPU 遍历回调负责元素计算，偏移单位为元素；连续输入的 rsqrt 快路径直接循环。CUDA 启动函数使用编译期 Kernel 参数，共用线程块和布局参数准备。

逐元素运算提供成员运算符和普通函数。

```cpp
// Tensor 类内，位于 namespace mtensor。
Tensor operator+(const Tensor& other) const;

// 普通函数，位于 namespace mtensor。
Tensor add(const Tensor& a, const Tensor& b);

// 一元负号及其普通函数形式。
Tensor operator-() const;
Tensor neg(const Tensor& a);
```

`operator+` 只调用 `add(*this, other)`，参数检查和计算逻辑统一写在 `add()` 中。减、乘、除和一元负号按相同方式组织。

`add()` 将结果写入新分配的 Tensor，通过移动或返回值消除返回。

`mul()` / `operator*` 表示对应位置逐元素相乘；矩阵乘法使用独立的 `matmul()` 接口。

两个 Tensor 的 dtype 和 device 必须相同，shape 按广播规则匹配。`x + eps`、`2 - x`、`x * 0.5f`、`1 / x` 等运算支持标量在任一侧。标量按 `fill_` 的规则转换为与 x 同 dtype、同 device 的零维 Tensor，再广播计算。因此整数 Tensor 与浮点标量混算时，先把标量转为整数，不会提升整个 Tensor。

普通数值类型使用模板计算。FP16/BF16 使用对应的数值转换或 CUDA 浮点类型。算子遇到未支持的 dtype 或 device 时抛出异常。

CPU 和 CUDA 逐元素运算支持不同 stride 的非连续输入；CUDA 输出为连续存储。零维标量按单个元素计算，默认空对象单独拒绝。

## 反向传播

前向计算完成后，当建图开启、输出 dtype 可求导，且至少一个输入要求梯度或已有 grad_node 时，算子创建 Node 并挂到输出。Node 和算子入口放在一起：Sigmoid、SiLU 在 `activation/activation.cpp`，Softmax 在 `activation/softmax.cpp`。推理时用守卫关闭建图。

| 算子 | Node | 输入梯度 |
| --- | --- | --- |
| `add(a, b)` | `AddNode` | `dA = G`, `dB = G` |
| `sub(a, b)` | `SubNode` | `dA = G`, `dB = -G` |
| `mul(a, b)` | `MulNode` | `dA = G * b`, `dB = G * a` |
| `div(a, b)` | `DivNode` | `dA = G / b`, `dB = -G * a / (b * b)` |
| `neg(a)` | `NegNode` | `dA = -G` |
| `sqrt(x)` | `SqrtNode` | `dX = G / (2 * sqrt(x))` |
| `exp(x)` | `ExpNode` | `dX = G * y`，复用前向输出 `y = exp(x)`，按所在设备执行逐元素乘法 |
| `log(x)` | `LogNode` | `dX = G / x`，使用前向输入并检查其版本 |
| `sigmoid(x)` | `SigmoidNode` | 令 `t = exp(-abs(x))`，在 FP32 中计算 `dX = (G * t) / ((1 + t) * (1 + t))`，最后写回原 dtype |
| `silu(x)` | `SiluNode` | CPU 和 CUDA 的 FP32 输入用 double 计算导数并乘上游梯度，避免导数过零时丢失精度。FP16/BF16 用 FP32 计算，最后写回原 dtype |
| `rsqrt(x)` | `RsqrtNode` | 正数输入：令 `y = 1 / sqrt(x)`，逐元素计算 `dX = -0.5 * G * y³` |

表中的 `G` 是引擎传入的上游梯度。反向在 `NogradNode` 下执行，不会继续建图。逐元素算子的梯度计算通过 `KernelTable` 分发给 [CPU](../backend/cpu/elementwise.cpp) 或 [CUDA](../backend/cuda/elementwise.cu)，只传递梯度的部分留在 Node（例如 `add` 的两个输入和 `sub` 的左侧）。

`rsqrt` 的反向在后端逐元素执行：`y` 和 `((-0.5 * y) * G) * y * y` 的中间结果保持 FP32，最后一次写回原 dtype，避免低精度中间 Tensor 反复舍入。

## 分发流程

```text
a + b
  ↓
Tensor::operator+                         src/ops/elementwise/elementwise.cpp
  ↓
add(a, b)                                src/ops/elementwise/elementwise.cpp
  ├─ 检查输入 shape、dtype、device 和空状态
  ├─ 对齐输入 shape，分配连续输出
  └─ add_out → KernelTable::add
       ├─ AddCPU(...)                    src/backend/cpu/elementwise.cpp
       └─ AddCUDA(...)                   src/backend/cuda/elementwise.cu
```

### 按 device 分发

`elementwise/elementwise.cpp` 检查参数、分配输出，再通过 `KernelTable` 按 device 调用已注册的后端函数。

CUDA 启动函数按 dtype 分发 kernel。输入指针指向各视图的首元素，shape 和 stride 作为 `CUDALayout` 按值传入。

`mini_infer/ops/elementwise.h` 包含 `mini_infer/core/tensor/tensor.h`。Tensor 运算符在头文件里声明，在 `src/ops/elementwise/elementwise.cpp` 中转发给对应算子。

### 按 dtype 分发

对外的 `add(const Tensor&, const Tensor&)` 保持普通函数，Tensor 的 dtype 在运行时决定。CPU 入口也使用普通函数，由它在 CPU 文件内选择模板实例：

```cpp
// src/backend/cpu/elementwise.cpp：CPU 侧的内部计算函数。
void AddCPU(const void* a, const void* b, void* out, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView b_stride, StrideView out_stride);

// src/backend/cpu/elementwise.cpp：匿名命名空间内的计算模板。
template <typename T>
void AddTypedCPU(const void* a, const void* b, void* out, ShapeView shape,
                 StrideView a_stride, StrideView b_stride,
                 StrideView out_stride);
```

`AddTypedCPU<T>()` 由同文件的 `AddCPU()` 实例化调用。输入指针只读、输出指针可写，均不转移所有权；模板按 shape 和 stride 遍历并计算，不负责分配、形状检查或设备选择。减、乘、除使用对应的内部模板函数。

- CPU 入口用 `switch` 选择 `AddTypedCPU<float>()`、`AddTypedCPU<std::int32_t>()` 等实例。
- CUDA 启动入口按 dtype 选择普通数值类型或半精度 kernel。
- `void*` 只描述地址；必须根据 dtype 转换成正确的元素指针，输入使用只读指针，输出使用可写指针。

FP16/BF16 使用 16 位编码，不能直接将编码作为整数参与浮点运算；它们在同一个 `switch` 中分发到专门的半精度计算路径：

- CPU 根据布局和指令集选择四则运算和开方的实现。取负只翻转符号位。
- CUDA：解码为 float 计算，再编码回 FP16/BF16；取负翻转符号位。

`add()` / `sub()` / `mul()` 的整数溢出采用固定位宽回绕：先用对应的无符号类型计算，再把位模式写回原类型；边界值已由 CPU 测试覆盖。整数 `div()` 向零截断，除零返回 0，最小值除以 -1 回绕为最小值。CPU 与 CUDA 共用这些整数规则。浮点四则运算遵循 IEEE 754，溢出得到无穷，NaN 继续传播。各 dtype 使用与其精度相符的误差范围。

### CPU 半精度逐元素运算

加、减、乘、除和开方的前向计算按以下顺序选择实现。只有编译时已启用的向量实现才参与运行时选择。

```text
FP16 / BF16 逐元素运算
    │
    ├─ 内存不连续 → 标量计算
    │
    └─ 内存连续
        ├─ FP16 且支持 AVX-512 FP16 → NativeHalf
        ├─ 支持 AVX2 + F16C 且元素数 ≥ 8 → WideHalf
        └─ 其他情况 → 标量计算
```

四则运算由 `BinaryHalfCPU` 检查两个输入和输出的布局。只要有一个不连续，就用 `ForEachOffset` 按各自的 stride 定位元素，再用 `BinaryHalfValue` 逐对计算。开方的输出连续，`SqrtTypedCPU` 只需检查输入。

布局连续时，`ContiguousHalf` 按上图选择计算路径。

- `NativeHalf` 每轮直接计算 32 个 FP16 元素，末尾不足 32 个时用掩码限制读写范围。
- `WideHalf` 每轮将 8 个 FP16 或 BF16 元素转成 FP32 计算，再转回原类型。剩余不足 8 个元素由 `ContiguousHalf` 逐个处理。
- 标量路径每次用 FP32 计算一个结果，再写回原类型。

### CPU 半精度矩阵乘法

`MatmulCPU` 按 dtype 调用 `MatmulHalf<T>`。后者按当前 CPU 支持的指令集和输入值选择已编译的实现。两个 16 列内核同名，编译器根据输入指针类型选择 `MatmulAVX512` 的重载。

```text
MatmulCPU
    ├─ MatmulHalf<Float16>
    │   ├─ AVX-512F     → MatmulAVX512（16 列）
    │   ├─ AVX + F16C   → MatmulF16C（8 列）
    │   └─ 其余情况     → 标量计算
    └─ MatmulHalf<BFloat16>
        ├─ AVX-512 BF16 且两个输入均通过极小值检查 → MatmulAVX512（16 列）
        └─ 其余情况     → 标量计算
```

计算 `A[M, K] @ B[K, N]` 时，每个 FP32 累加器对应一个输出列。沿 K 维累加完才转回原类型，末块只写有效列。

- **FP16** 每轮将输入转为 FP32，沿 K 维推进 1 项。16 列路径只需 AVX-512F。若 B 的列步长不为 1（如 Linear 的转置权重）或末块列数不足，`PackHalfColumns` 将当前列块按行打包，供 A 的所有行复用。
- **BF16** 每轮沿 K 维取 2 项做点积，K 为奇数时末项配零。为避免点积指令将次正规数清零，任一输入出现 `0 < |x| < 2^-56` 的元素时，整次矩阵乘法回退到标量计算。

例如 `K = 33`、`N = 19` 时，两种 16 列实现都分两块写回，第一块写 16 列，第二块写 3 列。每块中，FP16 每行累加 33 轮，BF16 每行累加 17 轮。

## 新算子如何划分精度类型

按每个输出的数学语义选 Type，前向和各输入梯度分别判断。CPU 和 CUDA 共用规则，换 kernel 或融合算子不改变分类。

| Type | 按顺序判断，命中即停 | 示例 | 验收 |
|---|---|---|---|
| A | 只复制、选取或变换位，不引入舍入 | neg、embedding 前向、sum 反向 | 位一致；极值等按选择语义精确比较 |
| B | 一次要求正确舍入的基础算术 | add、sub、mul 前向，exp 反向的上游梯度乘已保存输出 | 有限值 0 ULP |
| C | 局部公式，不对可变长度的一组数据累加 | div、log、SiLU、RoPE 成对旋转 | 逐元素误差 |
| D | 需要累加、统计量或点积，归约顺序会影响结果 | matmul、RMSNorm、Attention、embedding 反向 | 相对 RMS 和最大绝对误差都达标 |

例如 `sum` 前向累加一组值，属于 D；反向只广播梯度，属于 A。若广播算子的反向还要把多个梯度求和，求和结果按 D 验收。新增精度用例时在 `tests/precision/precision_gate.py` 的 `TYPES` 中登记算子和阶段，不按设备另设容差。

- [测试中的判定公式和接入方式](../../tests/README.md#数值精度检查)

## 已实现的计算

- `sqrt()`、`rsqrt()`、`exp()`、`log()`、`sigmoid()`、`silu()` 支持 stride。整数输入提升到 FP32。
- `softmax(x, dim)` 支持 CPU/CUDA 的 8 种 dtype，默认沿最后一维计算。[CPU](../backend/cpu/activation.cpp) 和 [CUDA](../backend/cuda/activation.cu) 分别复用各自的基础算子，前后向都通过 `KernelTable` 分发。减最大值、指数、求和和除法都在 FP32 中完成；浮点输出保留 dtype，整数先转 FP32 后计算、不建反向节点。低精度输入的反向用未舍入的 FP32 概率计算梯度，最后转回输入 dtype。
- `sum()` 支持全元素和指定维度归约。浮点用 FP32 累加，结果保持输入 dtype。整数结果为 Int64，按 64 位回绕。
- `mean()` 支持全元素和指定维度归约。前后向都通过 `KernelTable` 分发；后端前向复用 `sum()` 和乘法，反向缩放上游梯度后广播，不物化输入大小的梯度缓冲区。
- `max()`、`min()` 支持 CPU/CUDA 的全元素和指定维度归约，沿用负维度和 `keepdim`。支持非连续输入，只返回极值，保留输入 dtype 和 device；浮点输入的并列极值平分上游梯度。归约组含 NaN 时返回 NaN，反向只在该组的 NaN 之间平分梯度。
- 二维 `matmul()` 的 CPU/CUDA 前向支持 8 种 dtype。浮点反向通过 `KernelTable` 分发，后端复用 `matmul_out` 计算 `dA = G @ Bᵀ` 和 `dB = Aᵀ @ G`。
- FP16/BF16 RMSNorm 在 CPU 上按行遍历，在 CUDA 上使用专用 kernel。两条路径都在 FP32 中计算，最后才写回低精度输出和梯度。SiLU 前向用 double 处理 `x < -80` 的负尾，反向对 FP32 输入使用 double 中间量，FP16/BF16 使用 FP32 中间量。[精度排查](../../note/code/算子精度问题.md)
- 词嵌入、RoPE、因果注意力和交叉熵均接入 CPU/CUDA 前向及反向。[GPT 示例](../../examples/nanogpt/README.md)
- `packed_rope()` 按 `cu_seqlens` 划分序列，并使用各自的位置偏移。反向按同样的边界和偏移做逆旋转。
- `paged_causal_attention()` 按块地址读写分页 KV，同一批可混合变长 prefill 和 decode。反向按序列重算 softmax，复用已有 CPU/CUDA 反向内核，只对本轮 Q/K/V 求梯度。历史 KV 参与计算并作为常量保存。
- 交叉熵在 [CPU](../backend/cpu/cross_entropy.cpp) 和 [CUDA](../backend/cuda/cross_entropy.cu) 各有一个前后向实现文件。CPU 反向复用后端 Softmax；调用层不区分设备，统一查表。
- CPU 因果注意力按头、查询位置和可见前缀遍历，计算缩放点积、Softmax 和 V 的加权和；反向按输入位置累加梯度。CUDA 使用专用 kernel。

## 待办

- [ ] 原地算子接口，例如 `add_()` 和 `operator+=`。
- [ ] `softplus()`、`argmax()` 和 `topk()`。
- [ ] `index_select()`、`gather()` 和 `scatter_add()`。
- [ ] `rms_norm_zero_centered()`、`rms_norm_gated()` 和 `layer_norm()`。
- [ ] MRoPE、`depthwise_causal_conv1d()` 和 `gated_delta_rule()`。

[构建与测试](../../tests/README.md)
