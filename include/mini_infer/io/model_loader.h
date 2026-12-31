#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

// 接收模型目录或其中的 config.json。
std::unique_ptr<Model> LoadModel(const std::filesystem::path& path, Device device);
// 用已解析的架构构造模型，从配置记录的模型目录加载权重。
std::unique_ptr<CausalLM> LoadCausalLM(const ModelConfig& config, Device device,
                                       const LoadConfig& load_config = {});
void SaveModel(const std::filesystem::path& directory, const Model& model);

} // namespace mtensor
