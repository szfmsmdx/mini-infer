#pragma once

#include <cstddef>
#include <optional>

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor {

struct CacheConfig {
    std::size_t block_size = 16; // 每个 KV 块的 token 数。
    double kv_cache_ratio = 0.9; // 扣除 prefill 峰值后分给 KV 的比例。
    std::optional<Dtype> kv_cache_dtype = std::nullopt; // 省略或 auto 时沿用模型的 K/V 激活类型。

    void validate() const;
    Dtype resolve_kv_cache_dtype(Dtype model_dtype) const;
};

} // namespace mtensor
