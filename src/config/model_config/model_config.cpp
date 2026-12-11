#include <fstream>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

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
