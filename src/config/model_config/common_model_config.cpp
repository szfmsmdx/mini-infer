#include <stdexcept>

#include "mini_infer/config/model_config/common_model_config.h"

namespace mtensor {

CommonModelConfig::CommonModelConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : vocab_size(vocab_size), context_length(context_length), channels(channels), heads(heads), layers(layers) {}

void CommonModelConfig::validate() const {
    if (vocab_size <= 0 || context_length <= 0 || channels <= 0 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("Model dimensions must be positive");
    }
}

} // namespace mtensor
