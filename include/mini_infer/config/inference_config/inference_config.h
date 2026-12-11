#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <vector>

#include "mini_infer/config/common_config.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/tensor/device.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct BlockManagerConfig {
    std::size_t block_size = 16; // 每个 KV 块的 token 数。
    double kv_cache_ratio = 0.9; // 扣除 prefill 峰值后分给 KV 的比例。

    // 建池时由调用方填入，不从 YAML 读取。
    std::size_t budget_bytes = 0;
    int num_layers = 0;
    int kv_width = 0;
    Device device = Device::kCPU;

    void validate() const;
};

struct SchedulerConfig {
    std::size_t max_batch_size = 0;
    std::size_t max_batched_tokens = std::numeric_limits<std::size_t>::max(); // 省略时不限制每轮输入 token 数。
    BlockManagerConfig block_manager_config{};

    void validate() const;
};

struct SamplingConfig {
    std::vector<std::int32_t> eos_token_ids;

    bool is_eos(std::int32_t token_id) const;
};

struct WorkerConfig {
    int max_batch_size = 0;
    Device device = Device::kCPU;
    ModelConfig model_config;
    SamplingConfig sampling_config{};

    void set_model_config(ModelConfig config);

private:
    static SamplingConfig load_sampling_config(const CommonModelConfig& model);
};

struct InferenceConfig : CommonConfig {
    std::size_t max_new_token = 0; // 请求未指定时的默认生成上限。
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max(); // 不指定时沿用模型的 context_length。
    SchedulerConfig scheduler_config;
    WorkerConfig worker_config;

    static InferenceConfig load_from_yaml(const YAML::Node& setting);
    void validate() const override;
};

} // namespace mtensor
