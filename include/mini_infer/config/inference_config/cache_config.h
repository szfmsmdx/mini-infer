#pragma once

#include <cstddef>

namespace mtensor {

struct CacheConfig {
    std::size_t block_size = 16; // 每个 KV 块的 token 数。
    double kv_cache_ratio = 0.9; // 扣除 prefill 峰值后分给 KV 的比例。

    void validate() const;
};

} // namespace mtensor
