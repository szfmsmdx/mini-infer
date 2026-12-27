#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 沿 x 的最后一维归一化；weight 是与该维等长的一维权重。
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps);

// 仅用于 NoGradGuard 下的推理。out 与 x 同形、同类型、同设备，连续且不与输入共享存储。
Tensor& rms_norm_out(const Tensor& x, const Tensor& weight, float eps, Tensor& out);

}  // namespace mtensor
