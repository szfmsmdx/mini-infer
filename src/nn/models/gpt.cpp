#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/nn/modules/weight_init.h"
#include "mini_infer/core/tensor/tensor.h"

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

Tensor GPT::forward(const ModelInput& model_input) {
    const auto& items = model_input.items();
    if (items.empty()) throw std::invalid_argument("GPT requires at least one input sequence");
    const auto tokens = items.front().num_input_tokens();
    const auto context_length = static_cast<std::size_t>(config_.context_length);
    std::vector<Tensor> inputs;
    inputs.reserve(items.size());
    for (const auto& item : items) {
        if (item.num_input_tokens() != tokens) {
            throw std::invalid_argument("GPT expects the same number of input tokens in each sequence");
        }
        if (item.kv_len() > context_length || tokens > context_length - item.kv_len()) {
            throw std::invalid_argument("GPT input sequence exceeds context_length");
        }
        inputs.push_back(item.input_ids());
    }

    const Tensor ids = stack(std::move(inputs));
    Tensor x = token_embedding_->forward(ids.reshape({-1})).reshape({ids.size(0), ids.size(1), config_.channels});
    for (const auto& layer : decoder_layers_) {
        x = layer->forward(x, model_input);
    }
    // 输出投影与词嵌入共享参数，两路梯度累加到同一份权重。
    const Tensor logits = final_norm_->forward(x.reshape({-1, config_.channels}))
                              .matmul(token_embedding_->weight().transpose(0, 1));
    if (items.size() == 1) return logits;
    return logits.reshape({ids.size(0), ids.size(1), config_.vocab_size});
}

}  // namespace mtensor
