#include <filesystem>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "mini_infer/io/model_loader.h"
#include "io/weight_loader.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/nn/models/llama.h"

namespace mtensor {

namespace fs = std::filesystem;

namespace {

std::unique_ptr<Model> DispatchModel(const ModelConfig& config, Device device) {
    const auto type = std::visit([](const auto& cfg) { return cfg.model_type; }, config);
    if (type == GPTConfig::kModelType) return std::make_unique<GPT>(std::get<GPTConfig>(config), device);
    if (type == LlamaConfig::kModelType) return std::make_unique<Llama>(std::get<LlamaConfig>(config), device);
    throw std::invalid_argument("No model implementation for " + std::string(type));
}

} // namespace

std::unique_ptr<Model> LoadModel(const std::filesystem::path& path, Device device) {
    const auto config_file = path.filename() == "config.json" ? path : path / "config.json";
    const auto config = LoadModelConfig(config_file);
    NoGradGuard no_grad;
    auto model = DispatchModel(config, device);
    model->load_weights(config_file.parent_path() / "model.safetensors");
    return model;
}

void SaveModel(const fs::path& directory, const Model& model) {
    // 先写完整，再替换同名文件。其他仓库文件不属于本次导出。
    fs::create_directories(directory);
    const auto staging = directory / ".saving";
    if (!fs::create_directory(staging)) throw std::runtime_error("Model save already in progress");
    const auto backup = staging / "previous";
    std::vector<fs::path> installed, previous;
    try {
        NoGradGuard no_grad;
        SaveModelConfig(staging / "config.json", model.config());
        SaveWeights(staging / "model.safetensors", model);

        fs::create_directory(backup);
        for (const auto* name : {"model.safetensors", "config.json"}) {
            const auto target = directory / name;
            if (fs::exists(target)) {
                if (!fs::is_regular_file(target)) throw std::runtime_error("Not a model file: " + target.string());
                fs::rename(target, backup / name);
                previous.push_back(target);
            }
            fs::rename(staging / name, target);
            installed.push_back(target);
        }
    } catch (...) {
        for (const auto& file : installed) fs::remove(file);
        for (const auto& file : previous) fs::rename(backup / file.filename(), file);
        fs::remove_all(staging);
        throw;
    }
    fs::remove_all(staging);
}

} // namespace mtensor
