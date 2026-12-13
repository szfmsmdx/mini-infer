#pragma once

#include <filesystem>
#include <variant>

#include "mini_infer/config/model_config/gpt_config.h"
#include "mini_infer/config/model_config/llama_config.h"

namespace YAML {
class Node;
}

namespace mtensor {

using ModelConfig = std::variant<GPTConfig, LlamaConfig>;

ModelConfig LoadModelConfig(const YAML::Node& model_spec, const std::filesystem::path& yaml_path);
ModelConfig LoadModelConfig(const std::filesystem::path& path);
void SaveModelConfig(const std::filesystem::path& path, const ModelConfig& config);

CommonModelConfig GetCommonModelConfig(const ModelConfig& config);

} // namespace mtensor
