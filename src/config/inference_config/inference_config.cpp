#include <limits>
#include <stdexcept>
#include <string>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor {

InferenceConfig LoadInferenceConfig(const YAML::Node& setting) {
    const auto scheduler = GetNode(setting, "scheduler");

    InferenceConfig config;
    config.scheduler_config.max_batch_size = GetNode(scheduler, "max_batch_size").as<std::size_t>();
    if (const auto max_batched_tokens = scheduler["max_batched_tokens"]) {
        config.scheduler_config.max_batched_tokens = max_batched_tokens.as<std::size_t>();
    }
    if (const auto chunk_size = scheduler["chunk_size"]) {
        config.scheduler_config.chunk_size = chunk_size.as<std::size_t>();
    }
    if (const auto generation = setting["generation"]) {
        if (const auto limit = generation["max_new_token"]) {
            config.max_new_token = limit.as<std::size_t>();
        } else if (!generation["ignore_eos"]) {
            throw std::invalid_argument("generation requires max_new_token or ignore_eos");
        }
        if (const auto ignore_eos = generation["ignore_eos"]) {
            config.ignore_eos = ignore_eos.as<bool>();
        }
    }
    if (const auto max_seq_len = setting["max_seq_len"]) {
        config.max_seq_len = max_seq_len.as<std::size_t>();
    }
    if (const auto block_manager = scheduler["block_manager"]) {
        if (const auto block_size = block_manager["block_size"]) {
            config.cache_config.block_size = block_size.as<std::size_t>();
        }
        if (const auto ratio = block_manager["kv_cache_ratio"]) {
            config.cache_config.kv_cache_ratio = ratio.as<double>();
        }
    }
    if (const auto device = setting["device"]) {
        const auto name = device.as<std::string>();
        if (name == "cuda")
            config.device = Device::kCUDA;
        else if (name != "cpu")
            throw std::invalid_argument("device must be cpu or cuda");
    }
    config.validate();
    return config;
}

void SchedulerConfig::validate() const {
    if (max_batch_size == 0 || max_batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("max_batch_size must be in [1, INT_MAX]");
    }
    if (max_batched_tokens == 0) throw std::invalid_argument("max_batched_tokens must be positive");
}

void CacheConfig::validate() const {
    if (block_size == 0) throw std::invalid_argument("block_size must be positive");
    if (!(kv_cache_ratio > 0 && kv_cache_ratio <= 1)) {
        throw std::invalid_argument("kv_cache_ratio must be in (0, 1]");
    }
}

void InferenceConfig::validate() const {
    if (max_seq_len == 0) throw std::invalid_argument("max_seq_len must be positive");
    scheduler_config.validate();
    cache_config.validate();
#ifndef ENABLE_CUDA
    if (device == Device::kCUDA) throw std::invalid_argument("device cuda requires a CUDA build");
#endif
}

} // namespace mtensor
