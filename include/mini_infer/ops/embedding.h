#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 从 FP32、FP16 或 BF16 权重 [词表, 通道] 查表，Int32 token 输入 [序列]，输出 [序列, 通道]。
Tensor embedding(const Tensor& weight, const Tensor& indices);

// 仅用于 NoGradGuard 下的推理。out 为独立、连续的 [序列, 通道]，类型和设备与权重一致。
Tensor& embedding_out(const Tensor& weight, const Tensor& indices, Tensor& out);

}  // namespace mtensor
