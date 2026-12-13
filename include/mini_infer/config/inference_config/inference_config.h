#pragma once

#include <cstddef>
#include <limits>

#include "mini_infer/config/common_config.h"
#include "mini_infer/config/inference_config/scheduler_config.h"
#include "mini_infer/config/inference_config/cache_config.h"
#include "mini_infer/core/tensor/device.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct InferenceConfig : CommonConfig {
    Device device = Device::kCPU;
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max(); // 不指定时沿用模型的 context_length。
    std::size_t max_new_token = 0;                                     // 默认生成上限，Engine::submit 由调用方显式指定。
    SchedulerConfig scheduler_config;
    CacheConfig cache_config;

    void validate() const override;
};

InferenceConfig LoadInferenceConfig(const YAML::Node& setting);

} // namespace mtensor
