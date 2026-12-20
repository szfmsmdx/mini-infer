#pragma once

#include <string_view>

#include "mini_infer/config/model_config/model_config.h"

namespace mtensor {

struct LlamaConfig final : ModelConfig {
    static constexpr std::string_view kModelType = "llama";

    LlamaConfig()
        : ModelConfig(kModelType) {}

    int num_key_value_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool rope_interleaved = false;
    bool tie_word_embeddings = false;

    static LlamaConfig load_from_json(const nlohmann::json& fields);
    int kv_width() const override { return num_key_value_heads * head_dim; }
    nlohmann::json to_json() const override;
    void validate() const override;
};

} // namespace mtensor
