#pragma once

#include <cstdint>
#include <vector>

namespace mtensor {

struct ModelConfig;

struct SamplingConfig {
    std::vector<std::int32_t> eos_token_ids;

    static SamplingConfig load_from_model(const ModelConfig& model_config);
    bool is_eos(std::int32_t token_id) const;
};

} // namespace mtensor
