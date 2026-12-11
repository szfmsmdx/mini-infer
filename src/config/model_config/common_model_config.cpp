#include <fstream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/common_model_config.h"
#include "mini_infer/config/config_parser.h"
#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

CommonModelConfig::CommonModelConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : vocab_size(vocab_size), context_length(context_length), channels(channels), heads(heads), layers(layers) {}

ModelConfig CommonModelConfig::load_from_yaml(const YAML::Node& model_spec, const std::filesystem::path& yaml_path) {
    const auto model_dir = ReadPath(GetNode(model_spec, "base_model"), "model_dir", yaml_path);
    return load_from_json(model_dir / "config.json");
}

ModelConfig CommonModelConfig::load_from_json(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open model config: " + path.string());
    const auto fields = nlohmann::json::parse(input);
    const auto type = fields.at("model_type").get<std::string>();
    if (type == GPTConfig::kModelType) {
        auto config = GPTConfig::load_from_json(fields);
        config.model_dir = path.parent_path();
        return config;
    }
    if (type == LlamaConfig::kModelType) {
        auto config = LlamaConfig::load_from_json(fields);
        config.model_dir = path.parent_path();
        return config;
    }
    throw std::invalid_argument("Unsupported model: " + type);
}

Dtype CommonModelConfig::parse_dtype(std::string_view name) noexcept {
    return name == "bfloat16" ? Dtype::kBFloat16 : Dtype::kFloat32;
}

void CommonModelConfig::validate() const {
    if (vocab_size <= 0 || context_length <= 0 || channels <= 0 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("Model dimensions must be positive");
    }
}

} // namespace mtensor
