#include <limits>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/gpt_config.h"
#include "config/model_config/config_json.h"
#include "mini_infer/config/config_parser.h"

namespace mtensor {

GPTConfig::GPTConfig(int vocab_size, int context_length, int channels, int heads, int layers)
    : CommonModelConfig{vocab_size, context_length, channels, heads, layers} {
    model_type = kModelType;
}

GPTConfig GPTConfig::load_from_yaml(const YAML::Node& node) {
    GPTConfig config{
        GetNode(node, "vocab_size").as<int>(),
        GetNode(node, "context_length").as<int>(),
        GetNode(node, "channels").as<int>(),
        GetNode(node, "heads").as<int>(),
        GetNode(node, "layers").as<int>(),
    };
    if (const auto field = node["dtype"]) config.dtype = parse_dtype(field.as<std::string>());
    config.validate();
    return config;
}

void GPTConfig::validate() const {
    CommonModelConfig::validate();
    if (vocab_size < 2) throw std::invalid_argument("GPT needs at least two tokens");
    if (channels % heads != 0 || (channels / heads) % 2 != 0) {
        throw std::invalid_argument("GPT requires evenly sized attention heads with an even RoPE width");
    }
    if (channels > std::numeric_limits<int>::max() / 4) {
        throw std::invalid_argument("GPT MLP width exceeds the Tensor dimension range");
    }
}

GPTConfig GPTConfig::load_from_json(const nlohmann::json& fields) {
    GPTConfig config{ReadDimension(fields, "vocab_size"), ReadDimension(fields, "context_length"),
                     ReadDimension(fields, "channels"), ReadDimension(fields, "heads"), ReadDimension(fields, "layers")};
    config.dtype = parse_dtype(fields.value("dtype", fields.value("torch_dtype", std::string("float32"))));
    config.validate();
    return config;
}

nlohmann::json GPTConfig::to_json() const {
    return {{"model_type", model_type}, {"dtype", dtype_name(dtype)}, {"vocab_size", vocab_size}, {"context_length", context_length}, {"channels", channels}, {"heads", heads}, {"layers", layers}};
}

} // namespace mtensor
