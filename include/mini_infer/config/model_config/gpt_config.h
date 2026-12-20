#pragma once

#include <string_view>

#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

struct GPTConfig final : ModelConfig {
    static constexpr std::string_view kModelType = "mini_infer_gpt";

    GPTConfig(int vocab_size = 0, int context_length = 32, int channels = 48,
              int heads = 4, int layers = 2);
    static GPTConfig load_from_json(const nlohmann::json& fields);
    int kv_width() const override { return channels; }
    nlohmann::json to_json() const override;
    void validate() const override;
};

} // namespace mtensor
