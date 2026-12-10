#pragma once

#include <cstdint>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 从 FP32 logits [batch, vocab] 的指定行取最大值，按行号列表的顺序返回同设备 Int32 token ID。
// 并列最大时取最小 token ID。
Tensor greedy_sample(const Tensor& logits, const std::vector<std::int32_t>& sample_rows);

} // namespace mtensor
