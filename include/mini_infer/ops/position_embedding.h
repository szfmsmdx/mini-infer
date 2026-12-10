#pragma once

#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 对 [序列, 通道] 的每个头按相邻通道配对旋转，位置从 pos_offset 开始。
Tensor rope(const Tensor& x, int heads, float base = 10000.0f, int pos_offset = 0);

// x 为打包后的 [total_tokens, channels]，每条序列从对应的 position_offsets 开始。
Tensor packed_rope(const Tensor& x, int heads, const std::vector<int>& cu_seqlens,
                   const std::vector<int>& position_offsets, float base = 10000.0f, bool interleaved = true);

}  // namespace mtensor
