#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

#include "mini_infer/config/model_config/llama_config.h"
#include "config/model_config/config_json.h"

namespace mtensor {

LlamaConfig LlamaConfig::load_from_json(const nlohmann::json& fields) {
    const auto scaling = fields.find("rope_scaling");
    if (scaling != fields.end() && !scaling->is_null()) {
        if (!scaling->is_object() ||
            (!scaling->empty() && scaling->value("rope_type", scaling->value("type", std::string{})) != "default")) {
            throw std::invalid_argument("Llama only supports default RoPE scaling");
        }
    }
    LlamaConfig config;
    config.vocab_size = ReadDimension(fields, "vocab_size");
    config.context_length = ReadDimension(fields, "max_position_embeddings");
    config.channels = ReadDimension(fields, "hidden_size");
    config.heads = ReadDimension(fields, "num_attention_heads");
    config.head_dim = fields.contains("head_dim") && !fields.at("head_dim").is_null()
                          ? ReadDimension(fields, "head_dim")
                          : config.channels / config.heads;
    config.layers = ReadDimension(fields, "num_hidden_layers");
    config.intermediate_size = ReadDimension(fields, "intermediate_size");
    config.num_key_value_heads = fields.contains("num_key_value_heads") && !fields.at("num_key_value_heads").is_null()
                                     ? ReadDimension(fields, "num_key_value_heads")
                                     : config.heads;
    config.rms_norm_eps = fields.value("rms_norm_eps", config.rms_norm_eps);
    config.rope_theta = fields.value("rope_theta", config.rope_theta);
    config.rope_interleaved = fields.value("rope_interleaved", config.rope_interleaved);
    config.tie_word_embeddings = fields.value("tie_word_embeddings", config.tie_word_embeddings);
    config.eos_token_ids = ReadEosTokenIds(fields, config.vocab_size);
    config.dtype = parse_dtype(fields.value("dtype", fields.value("torch_dtype", std::string("float32"))));
    config.validate();
    return config;
}

void LlamaConfig::validate() const {
    CommonModelConfig::validate();
    if (channels % heads != 0 || head_dim <= 0 || head_dim % 2 != 0 ||
        head_dim > std::numeric_limits<int>::max() / heads ||
        num_key_value_heads <= 0 || heads % num_key_value_heads != 0) {
        throw std::invalid_argument("Invalid Llama attention head dimensions");
    }
    if (intermediate_size <= 0 || !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0 ||
        !std::isfinite(rope_theta) || rope_theta <= 0) {
        throw std::invalid_argument("Invalid Llama MLP, RMSNorm or RoPE configuration");
    }
}

nlohmann::json LlamaConfig::to_json() const {
    nlohmann::json fields{{"model_type", model_type}, {"torch_dtype", dtype_name(dtype)}, {"vocab_size", vocab_size}, {"max_position_embeddings", context_length}, {"hidden_size", channels}, {"num_attention_heads", heads}, {"head_dim", head_dim}, {"num_hidden_layers", layers}, {"intermediate_size", intermediate_size}, {"num_key_value_heads", num_key_value_heads}, {"rms_norm_eps", rms_norm_eps}, {"rope_theta", rope_theta}, {"rope_interleaved", rope_interleaved}, {"tie_word_embeddings", tie_word_embeddings}};
    WriteEosTokenIds(fields, eos_token_ids);
    return fields;
}

} // namespace mtensor
