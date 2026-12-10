#pragma once

#include <string_view>
#include <variant>

#include "mini_infer/config/common_config.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct CommonModelConfig : CommonConfig {
    CommonModelConfig(int vocab_size = 0, int context_length = 0, int channels = 0, int heads = 0, int layers = 0);

    int vocab_size;
    int context_length;
    int channels;
    int heads;
    int layers;

    void validate() const override;
};

struct GPTConfig final : CommonModelConfig {
    static constexpr std::string_view kModelType = "mini_infer_gpt";

    GPTConfig(int vocab_size = 0, int context_length = 32, int channels = 48,
              int heads = 4, int layers = 2);
    static GPTConfig load_from_yaml(const YAML::Node& node);
    void validate() const override;
};

using ModelConfig = std::variant<GPTConfig>;

CommonModelConfig GetCommonModelConfig(const ModelConfig& config);

} // namespace mtensor
