#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_infer/io/model_loader.h"
#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/nn/models/llama.h"

namespace mtensor {

namespace fs = std::filesystem;

std::unique_ptr<Model> LoadModel(const std::filesystem::path& path, Device device) {
    const auto config_file = path.filename() == "config.json" ? path : path / "config.json";
    return LoadCausalLM(*LoadModelConfig(config_file), device);
}

std::unique_ptr<CausalLM> LoadCausalLM(const ModelConfig& config, Device device,
                                       const LoadConfig& load_config) {
    NoGradGuard no_grad;
    std::unique_ptr<CausalLM> model;
    // 按实际配置类型构造模型，模型独占自己的配置，调用方可以继续复用原配置。
    if (const auto* gpt = dynamic_cast<const GPTConfig*>(&config)) {
        model = std::make_unique<GPT>(*gpt, device);
    } else if (const auto* llama = dynamic_cast<const LlamaConfig*>(&config)) {
        model = std::make_unique<Llama>(*llama, device);
    } else {
        throw std::invalid_argument("Unsupported model: " + std::string(config.model_type));
    }
    model->load_weights(config.model_dir / "model.safetensors", load_config);
    return model;
}

void SaveModel(const fs::path& directory, const Model& model) {
    model.save(directory);
}

void Model::save(const fs::path& directory) const {
    // 先写完整，再替换同名文件。其他仓库文件不属于本次导出。
    fs::create_directories(directory);
    const auto staging = directory / ".saving";
    if (!fs::create_directory(staging)) throw std::runtime_error("Model save already in progress");
    const auto backup = staging / "previous";
    std::vector<fs::path> installed, previous;
    try {
        NoGradGuard no_grad;
        SaveModelConfig(staging / "config.json", config());
        save_weights(staging / "model.safetensors");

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
