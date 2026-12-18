#pragma once

#include <cstddef>
#include <limits>

namespace mtensor {

struct SchedulerConfig {
    std::size_t max_batch_size = 0;
    std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max(); // 省略时不限制每轮输入 token 数。
    std::size_t chunk_size = 0;                                               // 每条请求每轮最多计算的 prefill token 数。0 关闭分块。

    void validate() const;
};

} // namespace mtensor
