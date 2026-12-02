#pragma once

#include <vector>

#include "mini_infer/tensor/tensor.h"

namespace mtensor {

// Q/K/V 是本轮的 FP32 [token 数, 通道]；缓存是本层的 [容量, 通道]。
// cached_token_len 是轮初有效长度，新 K/V 从该位置写入。
// K/V 缓存互不重叠，也不与 Q/K/V 共享存储。
// 反向只对本轮 Q/K/V 求梯度，历史 KV 当作常量。
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        Tensor& k_cache, Tensor& v_cache, int cached_token_len);

struct AttentionCache {
    Tensor k;
    Tensor v;
    int cached_token_len;
};

// [batch, token 数, 通道]，每条序列使用自己的缓存和有效长度。
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        std::vector<AttentionCache>& caches);

}  // namespace mtensor
