#pragma once

#include <cstddef>

#include "mini_infer/config/common_config.h"
#include "mini_infer/core/tensor/device.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct InferenceConfig : CommonConfig {
    Device device = Device::kCPU;
    std::size_t max_new_token = 0;  // 请求未指定时的默认生成上限。
    std::size_t max_seq_len = 1024; // 框架的单序列总长度上限（含 prompt）。接入 KV 块池后按容量设置。
    std::size_t max_batch_size = 0;
    std::size_t block_size = 16;           // 每个 KV 块的 token 数。
    std::size_t kv_cache_budget_bytes = 0; // Engine 的 K/V 总预算，启动时须至少容纳一个块。

    static InferenceConfig load_from_yaml(const YAML::Node& setting);
    void validate() const override;
};

} // namespace mtensor
