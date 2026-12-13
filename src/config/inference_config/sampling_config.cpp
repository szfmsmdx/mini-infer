#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

#include "mini_infer/config/inference_config/sampling_config.h"
#include "mini_infer/config/model_config/common_model_config.h"
#include "config/model_config/config_json.h"

namespace mtensor {

SamplingConfig SamplingConfig::load_from_model(const CommonModelConfig& model_config) {
    SamplingConfig config{model_config.eos_token_ids};
    const auto path = model_config.model_dir / "generation_config.json";
    if (!std::filesystem::exists(path)) return config;

    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open generation config: " + path.string());
    const auto fields = nlohmann::json::parse(input);
    if (fields.contains("eos_token_id") && !fields.at("eos_token_id").is_null()) {
        config.eos_token_ids = ReadEosTokenIds(fields, model_config.vocab_size);
    }
    return config;
}

bool SamplingConfig::is_eos(std::int32_t token_id) const {
    return std::find(eos_token_ids.begin(), eos_token_ids.end(), token_id) != eos_token_ids.end();
}

} // namespace mtensor
