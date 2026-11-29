#pragma once

#include <nlohmann/json_fwd.hpp>

#include "mini_infer/config/model_config.h"

namespace mtensor {

nlohmann::json EncodeModelConfig(const ModelConfig& config);
ModelConfig ParseModelConfig(const nlohmann::json& fields);

} // namespace mtensor
