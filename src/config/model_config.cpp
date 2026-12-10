#include <stdexcept>

#include "mini_infer/config/model_config.h"
#include "mini_infer/config/config_parser.h"
#include "config/decoder_shape.h"

namespace mtensor {

CommonModelConfig::CommonModelConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : vocab_size(vocab_size), context_length(context_length), channels(channels), heads(heads), layers(layers) {}

void CommonModelConfig::validate() const {
    if (vocab_size <= 0 || context_length <= 0 || channels <= 0 || heads <= 0 || layers <= 0) {
        throw std::invalid_argument("Model dimensions must be positive");
    }
}

GPTConfig::GPTConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : CommonModelConfig{vocab_size, context_length, channels, heads, layers} {}

GPTConfig GPTConfig::load_from_yaml(const YAML::Node& node) {
    GPTConfig config{
        GetNode(node, "vocab_size").as<int>(),
        GetNode(node, "context_length").as<int>(),
        GetNode(node, "channels").as<int>(),
        GetNode(node, "heads").as<int>(),
        GetNode(node, "layers").as<int>(),
    };
    config.validate();
    return config;
}

void GPTConfig::validate() const {
    CommonModelConfig::validate();
    if (vocab_size < 2) throw std::invalid_argument("GPT needs at least two tokens");
    CheckedDecoderHeads(channels, heads, "Invalid GPT channel count or head width");
}

CommonModelConfig GetCommonModelConfig(const ModelConfig& config) {
    auto model_config = std::visit([](const auto& value) -> CommonModelConfig { return value; }, config);
    model_config.validate();
    return model_config;
}

} // namespace mtensor
