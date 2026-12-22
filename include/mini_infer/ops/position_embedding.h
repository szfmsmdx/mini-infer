#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 对 [序列, 通道] 的每个头按相邻通道配对旋转，位置从 pos_offset 开始。
Tensor rope(const Tensor& x, int heads, float base = 10000.0f, int pos_offset = 0);

// x 为 [total_tokens, channels]，position_ids 是同设备的 Int32 向量，每行一个位置。
Tensor packed_rope(const Tensor& x, int heads, const Tensor& position_ids,
                   float base = 10000.0f, bool interleaved = true);

}  // namespace mtensor
