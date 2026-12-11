#include <algorithm>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <nlohmann/json.hpp>

#include "mini_infer/config/inference_config/inference_config.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/model_config/common_model_config.h"
#include "config/model_config/config_json.h"

namespace mtensor {

void WorkerConfig::set_model_config(ModelConfig config) {
    sampling_config = std::visit(load_sampling_config, config);
    model_config = std::move(config);
}

SamplingConfig WorkerConfig::load_sampling_config(const CommonModelConfig& model) {
    SamplingConfig config{model.eos_token_ids};
    const auto path = model.model_dir / "generation_config.json";
    if (!std::filesystem::exists(path)) return config;

    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open generation config: " + path.string());
    const auto fields = nlohmann::json::parse(input);
    if (fields.contains("eos_token_id") && !fields.at("eos_token_id").is_null()) {
        config.eos_token_ids = ReadEosTokenIds(fields, model.vocab_size);
    }
    return config;
}

bool SamplingConfig::is_eos(std::int32_t token_id) const {
    return std::find(eos_token_ids.begin(), eos_token_ids.end(), token_id) != eos_token_ids.end();
}

InferenceConfig InferenceConfig::load_from_yaml(const YAML::Node& setting) {
    const auto scheduler = GetNode(setting, "scheduler");
    const auto generation = GetNode(setting, "generation");

    InferenceConfig config;
    config.scheduler_config.max_batch_size = GetNode(scheduler, "max_batch_size").as<std::size_t>();
    if (const auto max_batched_tokens = scheduler["max_batched_tokens"]) {
        config.scheduler_config.max_batched_tokens = max_batched_tokens.as<std::size_t>();
    }
    config.max_new_token = GetNode(generation, "max_new_token").as<std::size_t>();
    if (const auto max_seq_len = setting["max_seq_len"]) {
        config.max_seq_len = max_seq_len.as<std::size_t>();
    }
    if (const auto block_manager = scheduler["block_manager"]) {
        if (const auto block_size = block_manager["block_size"]) {
            config.scheduler_config.block_manager_config.block_size = block_size.as<std::size_t>();
        }
        if (const auto ratio = block_manager["kv_cache_ratio"]) {
            config.scheduler_config.block_manager_config.kv_cache_ratio = ratio.as<double>();
        }
    }
    if (const auto device = setting["device"]) {
        const auto name = device.as<std::string>();
        if (name == "cuda")
            config.worker_config.device = Device::kCUDA;
        else if (name != "cpu")
            throw std::invalid_argument("device must be cpu or cuda");
    }
    config.validate();
    return config;
}

void BlockManagerConfig::validate() const {
    if (block_size == 0) throw std::invalid_argument("block_size must be positive");
    if (!(kv_cache_ratio > 0 && kv_cache_ratio <= 1)) {
        throw std::invalid_argument("kv_cache_ratio must be in (0, 1]");
    }
}

void SchedulerConfig::validate() const {
    if (max_batched_tokens == 0) throw std::invalid_argument("max_batched_tokens must be positive");
    block_manager_config.validate();
    if (max_batch_size == 0 || max_batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("max_batch_size must be in [1, INT_MAX]");
    }
}

void InferenceConfig::validate() const {
    if (max_seq_len == 0) throw std::invalid_argument("max_seq_len must be positive");
    scheduler_config.validate();
#ifndef ENABLE_CUDA
    if (worker_config.device == Device::kCUDA) throw std::invalid_argument("device cuda requires a CUDA build");
#endif
}

} // namespace mtensor
