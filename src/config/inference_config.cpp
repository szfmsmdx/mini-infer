#include <cstddef>
#include <stdexcept>
#include <string>

#include "mini_infer/config/inference_config.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor {

InferenceConfig InferenceConfig::load_from_yaml(const YAML::Node& setting) {
    const auto scheduler = GetNode(setting, "scheduler");
    const auto generation = GetNode(setting, "generation");

    InferenceConfig config;
    config.batch_size = GetNode(scheduler, "batch_size").as<std::size_t>();
    config.max_new_token = GetNode(generation, "max_new_token").as<std::size_t>();
    if (const auto max_seq_len = scheduler["max_seq_len"]) {
        config.max_seq_len = max_seq_len.as<std::size_t>();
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

void InferenceConfig::validate() const {
    if (max_seq_len == 0) throw std::invalid_argument("max_seq_len must be positive");
    if (batch_size == 0) throw std::invalid_argument("batch_size must be positive");
#ifndef ENABLE_CUDA
    if (device == Device::kCUDA) throw std::invalid_argument("device cuda requires a CUDA build");
#endif
}

} // namespace mtensor
