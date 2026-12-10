#include <fstream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

ModelConfig LoadModelConfig(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open model config: " + path.string());
    const auto fields = nlohmann::json::parse(input);
    const auto type = fields.at("model_type").get<std::string>();
    if (type == GPTConfig::kModelType) return GPTConfig::load_from_json(fields);
    if (type == LlamaConfig::kModelType) return LlamaConfig::load_from_json(fields);
    throw std::invalid_argument("Unsupported model: " + type);
}

void SaveModelConfig(const std::filesystem::path& path, const ModelConfig& config) {
    const auto fields = std::visit([](const auto& value) {
        value.validate();
        return value.to_json();
    },
                                   config);
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output << fields.dump(2) << '\n';
    output.close();
}

CommonModelConfig GetCommonModelConfig(const ModelConfig& config) {
    auto model_config = std::visit([](const auto& value) -> CommonModelConfig { return value; }, config);
    model_config.validate();
    if (std::holds_alternative<GPTConfig>(config)) {
        model_config.num_key_value_heads = model_config.heads;
        model_config.head_dim = model_config.channels / model_config.heads;
    }
    return model_config;
}

} // namespace mtensor
