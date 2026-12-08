#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "mini_infer/nn/models/gpt.h"
#include "mini_infer/core/autograd/autograd.h"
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
    NoGradGuard no_grad;
    const auto device = token_embedding_->weight().device();
    const auto& batches = model_input.batches();
    if (batches.empty()) throw std::invalid_argument("GPT requires at least one input sequence");
    const auto& offsets = model_input.cu_seqlens_q();
    const auto context_length = static_cast<std::size_t>(config_.context_length);
    Tensor ids({offsets.back()}, Dtype::kInt32, device);
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto& batch = batches[i];
        if (batch.kv_len() + batch.num_input_tokens() > context_length) {
            throw std::invalid_argument("GPT input sequence exceeds context_length");
        }
        ids.narrow(0, offsets[i], offsets[i + 1] - offsets[i]).copy_(batch.input_ids());
    }

    Tensor x = token_embedding_->forward(ids);
    for (const auto& layer : decoder_layers_) x = layer->forward(x, model_input);
    return final_norm_->forward(x).matmul(token_embedding_->weight().transpose(0, 1));
}

}  // namespace mtensor
