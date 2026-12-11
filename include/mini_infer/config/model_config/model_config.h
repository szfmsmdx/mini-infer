#pragma once

#include <filesystem>

#include "mini_infer/config/model_config/gpt_config.h"
#include "mini_infer/config/model_config/llama_config.h"

namespace mtensor {

void SaveModelConfig(const std::filesystem::path& path, const ModelConfig& config);

CommonModelConfig GetCommonModelConfig(const ModelConfig& config);

} // namespace mtensor
