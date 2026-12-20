#include <fstream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/model_config.h"
#include "mini_infer/config/model_config/gpt_config.h"
#include "mini_infer/config/model_config/llama_config.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor {

ModelConfig::ModelConfig(std::string_view type, int vocab_size, int context_length, int channels, int heads, int layers)
    : model_type(type), vocab_size(vocab_size), context_length(context_length), channels(channels), heads(heads), layers(layers) {}

Dtype ModelConfig::parse_dtype(std::string_view name) noexcept {
    return name == "bfloat16" ? Dtype::kBFloat16 : Dtype::kFloat32;
}

void ModelConfig::validate() const {
    if (vocab_size <= 0 || context_length <= 0 || channels <= 0 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("Model dimensions must be positive");
    }
}

std::unique_ptr<ModelConfig> LoadModelConfig(const YAML::Node& model_spec, const std::filesystem::path& yaml_path) {
    const auto model_dir = ReadPath(GetNode(model_spec, "base_model"), "model_dir", yaml_path);
    return LoadModelConfig(model_dir / "config.json");
}

std::unique_ptr<ModelConfig> LoadModelConfig(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open model config: " + path.string());
    const auto fields = nlohmann::json::parse(input);
    const auto type = fields.at("model_type").get<std::string>();
    std::unique_ptr<ModelConfig> config;
    if (type == GPTConfig::kModelType) {
        config = std::make_unique<GPTConfig>(GPTConfig::load_from_json(fields));
    } else if (type == LlamaConfig::kModelType) {
        config = std::make_unique<LlamaConfig>(LlamaConfig::load_from_json(fields));
    } else {
        throw std::invalid_argument("Unsupported model: " + type);
    }
    config->model_dir = path.parent_path();
    return config;
}

void SaveModelConfig(const std::filesystem::path& path, const ModelConfig& config) {
    config.validate();
    const auto fields = config.to_json();
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output << fields.dump(2) << '\n';
    output.close();
}

} // namespace mtensor
