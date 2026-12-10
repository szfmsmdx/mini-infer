#pragma once

#include <string_view>
#include <nlohmann/json_fwd.hpp>

#include "mini_infer/config/model_config/common_model_config.h"

namespace YAML {
class Node;
}

namespace mtensor {

struct GPTConfig final : CommonModelConfig {
    static constexpr std::string_view kModelType = "mini_infer_gpt";

    GPTConfig(int vocab_size = 0, int context_length = 32, int channels = 48,
              int heads = 4, int layers = 2);
    static GPTConfig load_from_yaml(const YAML::Node& node);
    static GPTConfig load_from_json(const nlohmann::json& fields);
    nlohmann::json to_json() const;
    void validate() const override;
};

} // namespace mtensor
