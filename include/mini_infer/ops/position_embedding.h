#pragma once

#include <utility>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

// 对 [序列, 通道] 的每个头按相邻通道配对旋转，位置从 pos_offset 开始。
Tensor rope(const Tensor& x, int heads, float base = 10000.0f, int pos_offset = 0);

// x 为 [total_tokens, channels]，position_ids 是同设备的 Int32 向量，每行一个位置。
Tensor packed_rope(const Tensor& x, int heads, const Tensor& position_ids,
                   float base = 10000.0f, bool interleaved = true);

// Q/K 共用位置和头宽。heads 是 Q 头数，K 的头数由列数推得。
std::pair<Tensor, Tensor> packed_rope(const Tensor& q, const Tensor& k, int heads, const Tensor& position_ids,
                                      float base = 10000.0f, bool interleaved = true);

// 仅用于 NoGradGuard 下的推理。原地旋转连续、互不共享存储的 Q 和 K。
void packed_rope_(Tensor& q, Tensor& k, int heads, const Tensor& position_ids,
                  float base = 10000.0f, bool interleaved = true);

}  // namespace mtensor
