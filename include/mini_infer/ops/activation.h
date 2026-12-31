#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

Tensor sigmoid(const Tensor& x);

// 逐元素计算 x * sigmoid(x)，输出形状与 x 相同；整数输入返回 FP32。
Tensor silu(const Tensor& x);

// 逐元素计算 silu(gate) * up。两个浮点张量须同形状、同类型、同设备。
Tensor swiglu(const Tensor& gate, const Tensor& up);

// 输入 [M,K]，两份权重的逻辑形状均为 [N,K]，返回 swiglu(x @ gate_weight.T, x @ up_weight.T)。
// 推理时，gate 和 up 可以各自使用普通权重或加载器打包的 CPU BF16 权重。
Tensor gate_up_swiglu(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight);

// 按当前输入和权重的布局查询推理时是否需要独立的 up 投影缓冲区，不受建图开关影响。
bool gate_up_swiglu_needs_up_buffer(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight);

// 仅限 NoGradGuard。out 为独立连续的 [M,N]；未融合时还需同规格的独立 up_buffer。
Tensor& gate_up_swiglu_out(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight,
                           Tensor& out, Tensor* up_buffer = nullptr);

// 沿 dim 归一化概率，内部使用 FP32。浮点输出保留 dtype，整数输出 FP32。
Tensor softmax(const Tensor& x, int dim = -1);

}  // namespace mtensor
