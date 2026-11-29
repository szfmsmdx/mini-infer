#include <stdexcept>

#include "mini_infer/config/model_config.h"
#include "ops/common/attention_shape.h"

namespace mtensor {

GPTConfig::GPTConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : CommonModelConfig{vocab_size, context_length, channels, heads, layers} {}

void GPTConfig::validate() const {
    CommonModelConfig::validate();
    if (vocab_size < 2) throw std::invalid_argument("GPT needs at least two tokens");
    CheckedDecoderHeads(channels, heads, "Invalid GPT channel count or head width");
}

} // namespace mtensor
