#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/config_parser.h"
#include "core/tensor/check.h"

namespace mtensor {

InferenceConfig LoadInferenceConfig(const YAML::Node& setting) {
    const auto scheduler = GetNode(setting, "scheduler");

    InferenceConfig config;
    if (const auto runtime = setting["runtime"]) {
        if (!runtime.IsMap()) throw std::invalid_argument("setting.runtime must be a mapping");
        if (const auto seed = runtime["seed"]) config.runtime_config.seed = seed.as<std::uint32_t>();
        if (const auto threads = runtime["num_threads"]) config.runtime_config.num_threads = threads.as<int>();
    }
    if (const auto load = setting["load"]) {
        if (!load.IsMap()) throw std::invalid_argument("setting.load must be a mapping");
        if (const auto weight_packing = load["weight_packing"]) {
            config.load_config.weight_packing = weight_packing.as<bool>();
        }
    }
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
        if (const auto dtype = block_manager["kv_cache_dtype"]) {
            const auto name = dtype.as<std::string>();
            if (name == "float32" || name == "fp32")
                config.cache_config.kv_cache_dtype = Dtype::kFloat32;
            else if (name == "float16" || name == "fp16")
                config.cache_config.kv_cache_dtype = Dtype::kFloat16;
            else if (name == "bfloat16" || name == "bf16")
                config.cache_config.kv_cache_dtype = Dtype::kBFloat16;
            else if (name != "auto")
                throw std::invalid_argument("kv_cache_dtype must be auto, float32, float16 or bfloat16");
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
    if (kv_cache_dtype) CheckFloatingDtype(*kv_cache_dtype, "Unsupported kv_cache_dtype");
}

Dtype CacheConfig::resolve_kv_cache_dtype(Dtype model_dtype) const {
    const auto dtype = kv_cache_dtype.value_or(model_dtype);
    if (dtype != Dtype::kFloat32 && dtype != model_dtype) {
        throw std::invalid_argument("kv_cache_dtype must match the model dtype or be float32");
    }
    return dtype;
}

void InferenceConfig::validate() const {
    if (max_seq_len == 0) throw std::invalid_argument("max_seq_len must be positive");
    scheduler_config.validate();
    cache_config.validate();
    runtime_config.validate(device);
#ifndef ENABLE_CUDA
    if (device == Device::kCUDA) throw std::invalid_argument("device cuda requires a CUDA build");
#endif
}

int InferenceConfig::resolve_max_input_tokens(int context_length) const {
    if (context_length <= 0) throw std::invalid_argument("context_length must be positive");
    scheduler_config.validate();
    auto per_request = std::min<std::size_t>(max_seq_len, context_length);
    if (scheduler_config.chunk_size) per_request = std::min(per_request, scheduler_config.chunk_size);

    // 先按整批预算截断，再检查 token 数能否用 ModelInput 的 int 偏移表示。
    const auto full_batch = static_cast<std::uint64_t>(per_request) * scheduler_config.max_batch_size;
    const auto tokens = std::min<std::uint64_t>(full_batch, scheduler_config.max_batched_tokens);
    if (tokens == 0 || tokens > std::numeric_limits<int>::max()) {
        throw std::length_error("Worker input exceeds the ModelInput token range");
    }
    return static_cast<int>(tokens);
}

} // namespace mtensor
