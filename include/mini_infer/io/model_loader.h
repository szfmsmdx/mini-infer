#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

// 接收模型目录或其中的 config.json。
std::unique_ptr<Model> LoadModel(const std::filesystem::path& path, Device device);
// 用已解析的架构构造模型并加载权重，不再读取 config.json。
std::unique_ptr<CausalLM> LoadCausalLM(const std::filesystem::path& model_dir, const ModelConfig& config, Device device);
void SaveModel(const std::filesystem::path& directory, const Model& model);

} // namespace mtensor
