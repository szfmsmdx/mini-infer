#pragma once

#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

struct AttentionCache {
    Tensor k;
    Tensor v;
    int cached_token_len;
};

// Q/K/V 为 FP32 [tokens, channels]；本层缓存为 [capacity, channels]。
// 新 K/V 从轮初 cached_token_len 写入，不更新长度。缓存互不重叠，也不与 Q/K/V 共享存储。
// 只对本轮 Q/K/V 求梯度。
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        AttentionCache& cache);

// [batch, token 数, 通道]，每条序列使用自己的缓存和有效长度。
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        std::vector<AttentionCache>& caches);

}  // namespace mtensor
