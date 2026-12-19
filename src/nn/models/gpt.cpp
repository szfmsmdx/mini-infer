#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include "mini_infer/nn/models/gpt.h"
#include "core/profiler/profiler.h"
#include "mini_infer/nn/modules/weight_init.h"
#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {
namespace {
constexpr float kNormEps = 1e-5f;
constexpr float kWeightStddev = 0.02f;

}  // namespace

GPT::GPT(GPTConfig config, Device device, std::uint32_t seed)
    : GPT(std::move(config), device, std::mt19937(seed)) {}

GPT::GPT(GPTConfig model_config, Device device, std::mt19937 rng)
    : CausalLM("GPT", std::move(model_config)) {
    const auto& config = std::get<GPTConfig>(this->config());
    config.validate();
    token_embedding_ = register_module("token_embedding", std::make_shared<Embedding>(
                                                              config.vocab_size, config.channels, device,
                                                              weight_init::make_normal_initializer(rng, kWeightStddev), dtype()));
    final_norm_ = std::make_shared<RMSNorm>(config.channels, kNormEps, device, dtype());
    const auto initializer = weight_init::make_normal_initializer(rng, kWeightStddev);
    const auto residual_initializer =
        weight_init::make_normal_initializer(rng, kWeightStddev / std::sqrt(2.0f * config.layers));
    decoder_layers_.reserve(static_cast<std::size_t>(config.layers));
    for (int layer_idx = 0; layer_idx < config.layers; ++layer_idx) {
        auto decoder = std::make_shared<SimpleDecoderLayer>(
            config.channels, config.heads, kNormEps, layer_idx, device,
            initializer, residual_initializer, dtype());
        decoder_layers_.push_back(register_module("decoder_" + std::to_string(layer_idx), decoder));
    }
    register_module("final_norm", final_norm_);
}

Tensor GPT::forward(const ModelInput& model_input) {
    profile::Scope trace(profile::Tag::Forward);
    const auto device = token_embedding_->weight().device();
    const auto& config = std::get<GPTConfig>(this->config());
    Tensor x = token_embedding_->forward(model_input.pack_ids(device, config.context_length));
    for (const auto& layer : decoder_layers_) x = layer->forward(x, model_input);
    const auto normalized = final_norm_->forward(x);
    profile::Scope head(profile::Tag::LMHead);
    return normalized.matmul(token_embedding_->weight().transpose(0, 1));
}

}  // namespace mtensor
