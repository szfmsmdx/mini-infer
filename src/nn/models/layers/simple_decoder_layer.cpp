#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mini_infer/nn/models/layers/simple_decoder_layer.h"
#include "core/profiler/profiler.h"
#include "mini_infer/inference/model_input.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/position_embedding.h"
#include "mini_infer/core/tensor/tensor.h"
#include "ops/common/attention_shape.h"

namespace mtensor {

SimpleDecoderLayer::SimpleDecoderLayer(int channels, int heads, float norm_eps, int kv_cache_slot,
                                       Device device,
                                       const WeightInitializer& initializer,
                                       const WeightInitializer& residual_initializer, Dtype dtype)
    : Module("SimpleDecoderLayer", {}, dtype), heads_(heads), kv_cache_slot_(kv_cache_slot) {
    if (HeadWidth(channels, heads) % 2 != 0) {
        throw std::invalid_argument("SimpleDecoderLayer requires an even RoPE head width");
    }
    if (channels > std::numeric_limits<int>::max() / 4) {
        throw std::invalid_argument("SimpleDecoderLayer MLP width exceeds the Tensor dimension range");
    }
    attention_norm_ = register_module("attention_norm", std::make_shared<RMSNorm>(channels, norm_eps, device, dtype));
    q_ = register_module("q", std::make_shared<Linear>(channels, channels, false, device, initializer, dtype));
    k_ = register_module("k", std::make_shared<Linear>(channels, channels, false, device, initializer, dtype));
    v_ = register_module("v", std::make_shared<Linear>(channels, channels, false, device, initializer, dtype));
    attention_projection_ = register_module(
        "attention_projection",
        std::make_shared<Linear>(channels, channels, false, device, residual_initializer, dtype));
    mlp_norm_ = register_module("mlp_norm", std::make_shared<RMSNorm>(channels, norm_eps, device, dtype));
    expand_ = register_module("expand", std::make_shared<Linear>(channels, 4 * channels, false, device, initializer, dtype));
    contract_ = register_module(
        "contract", std::make_shared<Linear>(4 * channels, channels, false, device, residual_initializer, dtype));
}

Tensor SimpleDecoderLayer::forward(const Tensor& x, const ModelInput& input) {
    profile::Context layer(kv_cache_slot_);
    const auto& offsets = input.cu_seqlens_q();
    if (x.dim() != 2 || x.size(0) != offsets.back()) {
        throw std::invalid_argument("SimpleDecoderLayer expects [total_tokens, channels] for paged input");
    }
    profile::Scope attn(profile::Tag::Attention);
    const Tensor attention_input = attention_norm_->forward(x);
    std::vector<int> positions;
    positions.reserve(input.batches().size());
    for (const auto& item : input.batches()) {
        positions.push_back(static_cast<int>(item.kv_len()));
    }
    const Tensor q = packed_rope(q_->forward(attention_input), heads_, offsets, positions);
    const Tensor k = packed_rope(k_->forward(attention_input), heads_, offsets, positions);
    const Tensor v = v_->forward(attention_input);
    const Tensor attention = paged_causal_attention(q, k, v, heads_, input, kv_cache_slot_);
    const Tensor residual = x + attention_projection_->forward(attention);
    attn.finish();
    profile::Scope mlp(profile::Tag::MLP);
    const Tensor mlp_input = mlp_norm_->forward(residual);
    const Tensor expanded = expand_->forward(mlp_input);
    return residual + contract_->forward(silu(expanded));
}

}  // namespace mtensor
