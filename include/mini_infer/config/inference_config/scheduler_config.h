#pragma once

#include <cstddef>
#include <limits>

namespace mtensor {

struct SchedulerConfig {
    std::size_t max_batch_size = 0;
    std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max(); // 省略时不限制每轮输入 token 数。

    void validate() const;
};

} // namespace mtensor
