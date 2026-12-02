#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "mini_infer/models/gpt.h"
#include "mini_infer/init.h"

namespace mtensor {
namespace {
constexpr float kNormEps = 1e-5f;
constexpr float kWeightStddev = 0.02f;

}  // namespace

GPT::GPT(GPTConfig config, Device device, std::uint32_t seed)
    : GPT(config, device, std::mt19937(seed)) {}

GPT::GPT(GPTConfig config, Device device, std::mt19937 rng)
    : CausalLM("GPT"), config_(config) {
    config_.validate();
    token_embedding_ = register_module("token_embedding", std::make_shared<Embedding>(
        config_.vocab_size, config_.channels, device,
        weight_init::make_normal_initializer(rng, kWeightStddev)));
    final_norm_ = std::make_shared<RMSNorm>(config_.channels, kNormEps, device);
    const auto initializer = weight_init::make_normal_initializer(rng, kWeightStddev);
    const auto residual_initializer =
        weight_init::make_normal_initializer(rng, kWeightStddev / std::sqrt(2.0f * config_.layers));
    decoder_layers_.reserve(static_cast<std::size_t>(config_.layers));
    for (int layer_idx = 0; layer_idx < config_.layers; ++layer_idx) {
        auto decoder = std::make_shared<SimpleDecoderLayer>(
            config_.channels, config_.heads, kNormEps, layer_idx, device,
            initializer, residual_initializer);
        decoder_layers_.push_back(register_module("decoder_" + std::to_string(layer_idx), decoder));
    }
    // MIGPT02 旧格式按顺序存权重，最终归一化必须在 Decoder 之后登记。
    register_module("final_norm", final_norm_);
}

// TODO: 实现 [B, S, D] 的三维 attention，按 items() 处理整个 batch。
Tensor GPT::forward(const ModelInput& model_input) {
    if (model_input.items().size() != 1) {
        throw std::invalid_argument("GPT expects exactly one sequence for two-dimensional attention");
    }
    const auto& model_input_item = model_input.items().front();
    const Tensor& input = model_input_item.input_ids();
    Tensor& k_cache = model_input_item.k_cache();
    Tensor& v_cache = model_input_item.v_cache();
    const std::size_t kv_len = model_input_item.kv_len();
    const auto context_length = static_cast<std::size_t>(config_.context_length);

    if (kv_len > context_length || model_input_item.num_input_tokens() > context_length - kv_len) {
        throw std::invalid_argument("GPT expects one token sequence within context_length");
    }

    Tensor x = token_embedding_->forward(input);
    for (const auto& layer : decoder_layers_) {
        x = layer->forward(
            x, k_cache, v_cache, kv_len);
    }
    // 输出投影与词嵌入共享参数，两路梯度累加到同一份权重。
    return final_norm_->forward(x).matmul(token_embedding_->weight().transpose(0, 1));
}

}  // namespace mtensor
