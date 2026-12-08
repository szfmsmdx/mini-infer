#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

class ModelInput;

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

// Q/K/V 为 FP32 [本轮总 token 数, channels]，序列边界取自 input。
// KV 块与 Q 同设备，按 [layers, 2 (K/V), block_size, channels] 连续存放。
// 按块表写入本层的新 K/V，返回同形状的注意力输出。不推进请求的 KV 长度。
// 反向只计算本轮 Q/K/V 的梯度，历史 KV 作为常量。
Tensor paged_causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, int layer);

}  // namespace mtensor
