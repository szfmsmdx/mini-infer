#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/models/layers/simple_decoder_layer.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "ops/common/attention_shape.h"
#include "ops/layout/stack.h"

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

Tensor SimpleDecoderLayer::forward(
    const Tensor& x, Tensor& k_cache, Tensor& v_cache, std::size_t kv_len) {
    if (kv_len > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::out_of_range("SimpleDecoderLayer: kv_len exceeds the supported position range");
    }
    std::vector<AttentionCache> caches{{k_cache[kv_cache_slot_], v_cache[kv_cache_slot_], static_cast<int>(kv_len)}};
    return forward_batch(x.unsqueeze(0), caches).squeeze(0);
}

Tensor SimpleDecoderLayer::forward(const Tensor& x, const ModelInput& input) {
    if (x.dim() != 3 || input.items().size() != static_cast<std::size_t>(x.size(0))) {
        throw std::invalid_argument("SimpleDecoderLayer expects [batch, tokens, channels] and matching inputs");
    }
    std::vector<AttentionCache> caches;
    caches.reserve(input.items().size());
    for (const auto& item : input.items()) {
        if (item.kv_len() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::out_of_range("SimpleDecoderLayer: kv_len exceeds the supported position range");
        }
        caches.push_back({item.k_cache()[kv_cache_slot_], item.v_cache()[kv_cache_slot_], static_cast<int>(item.kv_len())});
    }
    return forward_batch(x, caches);
}

Tensor SimpleDecoderLayer::forward_batch(const Tensor& x, std::vector<AttentionCache>& caches) {
    const int channels = x.size(2);
    const Tensor flat = x.reshape({-1, channels});
    const Tensor attention_input = attention_norm_->forward(flat);
    const Tensor q = q_->forward(attention_input).reshape(x.shape());
    const Tensor k = k_->forward(attention_input).reshape(x.shape());
    const Tensor v = v_->forward(attention_input).reshape(x.shape());
    std::vector<Tensor> rotated_q, rotated_k;
    rotated_q.reserve(caches.size());
    rotated_k.reserve(caches.size());
    for (int i = 0; i < x.size(0); ++i) {
        const int position = caches[i].cached_token_len;
        rotated_q.push_back(rope(q[i], heads_, 10000.0f, position));
        rotated_k.push_back(rope(k[i], heads_, 10000.0f, position));
    }
    const Tensor attention = causal_attention(Stack(std::move(rotated_q)), Stack(std::move(rotated_k)), v, heads_, caches);
    const Tensor residual = flat + attention_projection_->forward(attention.reshape({-1, channels}));
    const Tensor mlp_input = mlp_norm_->forward(residual);
    const Tensor expanded = expand_->forward(mlp_input);
    return (residual + contract_->forward(silu(expanded))).reshape(x.shape());
}

}  // namespace mtensor
