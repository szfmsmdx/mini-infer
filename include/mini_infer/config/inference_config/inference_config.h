#pragma once

#include <cstddef>
#include <limits>

#include "mini_infer/config/inference_config/scheduler_config.h"
#include "mini_infer/config/inference_config/cache_config.h"
#include "mini_infer/config/inference_config/load_config.h"
#include "mini_infer/core/runtime/environment.h"
#include "mini_infer/core/tensor/device.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct InferenceConfig {
    Device device = Device::kCPU;
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max(); // 不指定时沿用模型的 context_length。
    std::size_t max_new_token = 0;                                     // 默认生成上限，Engine::submit 由调用方显式指定。
    bool ignore_eos = false;                                           // 为 true 时将 EOS 当作普通 token，仍受生成长度和上下文限制。
    SchedulerConfig scheduler_config;
    CacheConfig cache_config;
    LoadConfig load_config;
    RuntimeConfig runtime_config;

    void validate() const;
    // 单轮前向最多处理的输入 token 数，不含已缓存的历史 token。
    int resolve_max_input_tokens(int context_length) const;
};

InferenceConfig LoadInferenceConfig(const YAML::Node& setting);

} // namespace mtensor
