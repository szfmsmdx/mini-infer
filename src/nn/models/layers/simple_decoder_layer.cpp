#include <cstddef>
#include <memory>
#include <stdexcept>

#include "mini_infer/nn/models/layers/simple_decoder_layer.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "mini_infer/core/tensor/tensor.h"
#include "config/decoder_shape.h"

namespace mtensor {

SimpleDecoderLayer::SimpleDecoderLayer(int channels, int heads, float norm_eps, int kv_cache_slot,
                                       Device device,
                                       const WeightInitializer& initializer,
                                       const WeightInitializer& residual_initializer)
    : Module("SimpleDecoderLayer"),
      heads_(CheckedDecoderHeads(channels, heads,
                                 "SimpleDecoderLayer expects positive dimensions and an even head width")),
      kv_cache_slot_(kv_cache_slot) {
    attention_norm_ = register_module("attention_norm", std::make_shared<RMSNorm>(channels, norm_eps, device));
    q_ = register_module("q", std::make_shared<Linear>(channels, channels, false, device, initializer));
    k_ = register_module("k", std::make_shared<Linear>(channels, channels, false, device, initializer));
    v_ = register_module("v", std::make_shared<Linear>(channels, channels, false, device, initializer));
    attention_projection_ = register_module(
        "attention_projection",
        std::make_shared<Linear>(channels, channels, false, device, residual_initializer));
    mlp_norm_ = register_module("mlp_norm", std::make_shared<RMSNorm>(channels, norm_eps, device));
    expand_ = register_module("expand", std::make_shared<Linear>(channels, 4 * channels, false, device, initializer));
    contract_ = register_module(
        "contract", std::make_shared<Linear>(4 * channels, channels, false, device, residual_initializer));
}

Tensor SimpleDecoderLayer::forward(const Tensor& x, const ModelInput& input) {
    NoGradGuard no_grad;
    const auto& offsets = input.cu_seqlens_q();
    if (x.dim() != 2 || x.size(0) != offsets.back()) {
        throw std::invalid_argument("SimpleDecoderLayer expects [total_tokens, channels] for paged input");
    }
    const Tensor attention_input = attention_norm_->forward(x);
    Tensor q = q_->forward(attention_input);
    Tensor k = k_->forward(attention_input);
    const Tensor v = v_->forward(attention_input);
    for (std::size_t i = 0; i < input.batches().size(); ++i) {
        const int start = offsets[i];
        const int count = offsets[i + 1] - start;
        const int position = static_cast<int>(input.batches()[i].kv_len());
        auto q_rows = q.narrow(0, start, count);
        auto k_rows = k.narrow(0, start, count);
        q_rows.copy_(rope(q_rows, heads_, 10000.0f, position));
        k_rows.copy_(rope(k_rows, heads_, 10000.0f, position));
    }
    const Tensor attention = paged_causal_attention(q, k, v, heads_, input, kv_cache_slot_);
    const Tensor residual = x + attention_projection_->forward(attention);
    const Tensor mlp_input = mlp_norm_->forward(residual);
    const Tensor expanded = expand_->forward(mlp_input);
    return residual + contract_->forward(silu(expanded));
}

}  // namespace mtensor
