#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "config/model_config_json.h"

namespace mtensor {

nlohmann::json EncodeModelConfig(const ModelConfig& config) {
    return std::visit([](const GPTConfig& value) -> nlohmann::json {
        value.validate();
        return {{"model_type", GPTConfig::kModelType}, {"vocab_size", value.vocab_size}, {"context_length", value.context_length}, {"channels", value.channels}, {"heads", value.heads}, {"layers", value.layers}};
    },
                      config);
}

ModelConfig ParseModelConfig(const nlohmann::json& fields) {
    const auto type = fields.at("model_type").get<std::string>();
    if (type != GPTConfig::kModelType) throw std::invalid_argument("Unsupported model: " + type);
    // JSON 数值转 int 时可能截断，先按维度的取值范围检查。
    const auto dimension = [&](const char* name) {
        const auto& value = fields.at(name);
        if (!value.is_number_integer() || value <= 0 || value > std::numeric_limits<int>::max()) {
            throw std::invalid_argument(std::string("Invalid model dimension: ") + name);
        }
        return value.get<int>();
    };
    GPTConfig config{dimension("vocab_size"), dimension("context_length"), dimension("channels"),
                     dimension("heads"), dimension("layers")};
    config.validate();
    return config;
}

ModelConfig LoadModelConfig(const std::filesystem::path& path) {
    std::ifstream input(path);
    return ParseModelConfig(nlohmann::json::parse(input));
}

} // namespace mtensor
