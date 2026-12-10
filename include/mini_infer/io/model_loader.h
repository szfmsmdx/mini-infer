#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/nn/models/model.h"

namespace mtensor {

// 接收模型目录或其中的 config.json。
std::unique_ptr<Model> LoadModel(const std::filesystem::path& path, Device device);
void SaveModel(const std::filesystem::path& directory, const Model& model);

} // namespace mtensor
