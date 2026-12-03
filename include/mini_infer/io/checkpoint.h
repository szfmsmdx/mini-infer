#pragma once

#include <filesystem>
#include <memory>

#include "mini_infer/nn/models/model.h"
#include "mini_infer/tokenizer/tokenizer.h"

namespace mtensor {

struct Checkpoint {
    std::unique_ptr<Model> model;
    std::unique_ptr<Tokenizer> tokenizer;
};

void SaveCheckpoint(const std::filesystem::path& directory, const Model& model,
                    const Tokenizer& tokenizer);
Checkpoint LoadCheckpoint(const std::filesystem::path& path, Device device);
Checkpoint LoadCheckpoint(const ModelConfig& expected, const std::filesystem::path& directory, Device device);
ModelConfig LoadModelConfig(const std::filesystem::path& path);

} // namespace mtensor
