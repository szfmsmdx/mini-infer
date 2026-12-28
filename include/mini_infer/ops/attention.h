#pragma once

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

class ModelInput;

struct AttentionCache {
    Tensor k;
    Tensor v;
    int cached_token_len;
};

// Q/K/V 为相同 dtype 的 FP32、FP16 或 BF16 矩阵 [tokens, channels]。
// 本层缓存为 [capacity, channels]，dtype 与输入相同或为 FP32。
// 新 K/V 从轮初 cached_token_len 写入，不更新长度。缓存互不重叠，也不与 Q/K/V 共享存储。
// 只对本轮 Q/K/V 求梯度。
Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        AttentionCache& cache);

// Q/K/V 为相同 dtype 的 FP32、FP16 或 BF16 矩阵，行数为本轮总 token 数。heads 为 Q 头数，K/V 的列数为 KV 头数 × head_dim。
// 每组连续 Q 头共享一个 KV 头；两者头数相同即 MHA。KV 块按 [layers, 2, block_size, K/V 列数] 存放，类型同输入或为 FP32。
// 按块表写入本层的新 K/V，返回同形状的注意力输出。不推进请求的 KV 长度。
// 反向只计算本轮 Q/K/V 的梯度，历史 KV 作为常量。
Tensor paged_causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, int layer);

// 按 Q 的头宽和精度查询推理时是否需要独立的 FP32 暂存区。
bool paged_causal_attention_needs_fp32_buffer(int head_dim, Dtype dtype);

// 仅用于 NoGradGuard 下的推理。out 与 Q 同形同类型，需要 FP32 暂存区时其形状也与 Q 一致。
// 两个缓冲区须连续、位于输入设备且与输入、KV 块及彼此独立。
Tensor& paged_causal_attention_out(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                                   const ModelInput& input, int layer, Tensor& out, Tensor* fp32_buffer = nullptr);

}  // namespace mtensor
