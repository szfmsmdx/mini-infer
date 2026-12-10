#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/inference_config/inference_config.h"

inline std::filesystem::path ConfigPath(int argc, char** argv) {
    if (argc == 1) return "examples/gpt.yaml";
    if (argc != 3 || std::string_view(argv[1]) != "--config" || argv[2][0] == '\0') {
        throw std::invalid_argument(std::string("Usage: ") + argv[0] + " [--config <config.yaml>]");
    }
    return argv[2];
}

inline YAML::Node ReadBaseModel(const YAML::Node& root) {
    using mtensor::GetNode;
    if (const auto legacy = root["model"]) return legacy;
    return GetNode(GetNode(root, "model_spec"), "base_model");
}

using mtensor::ReadPath;

inline mtensor::InferenceConfig ReadInference(const YAML::Node& root) {
    using namespace mtensor;
    if (const auto setting = root["setting"]) return InferenceConfig::load_from_yaml(setting);
    const auto name = GetNode(GetNode(root, "model"), "device").as<std::string>();
    InferenceConfig config;
    config.max_batch_size = 1;
    config.max_new_token = 160;
    if (name != "cpu" && name != "cuda" && name != "auto") {
        throw std::invalid_argument("model.device must be auto, cpu or cuda");
    }
#ifdef ENABLE_CUDA
    if (name == "auto") config.device = Device::kCUDA;
#endif
    if (name == "cuda") config.device = Device::kCUDA;
    config.validate();
    return config;
}
