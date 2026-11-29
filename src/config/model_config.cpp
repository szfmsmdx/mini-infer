#include <stdexcept>

#include "mini_infer/config/model_config.h"

namespace mtensor {

void CommonModelConfig::validate() const {
    if (vocab_size <= 0 || context_length <= 0 || channels <= 0 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("Model dimensions must be positive");
    }
}

CommonModelConfig ModelDimensions(const ModelConfig& config) {
    return std::visit([](const auto& value) -> CommonModelConfig { return value; }, config);
}

} // namespace mtensor
