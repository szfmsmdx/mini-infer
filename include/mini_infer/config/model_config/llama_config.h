#pragma once

#include <string_view>
#include <nlohmann/json_fwd.hpp>

#include "mini_infer/config/model_config/common_model_config.h"

namespace mtensor {

struct LlamaConfig final : CommonModelConfig {
    static constexpr std::string_view kModelType = "llama";

    LlamaConfig() { model_type = kModelType; }

    int intermediate_size = 0;
    int num_key_value_heads = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool rope_interleaved = false;
    bool tie_word_embeddings = false;

    static LlamaConfig load_from_json(const nlohmann::json& fields);
    nlohmann::json to_json() const;
    void validate() const override;
};

} // namespace mtensor
