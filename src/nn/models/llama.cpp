#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "mini_infer/nn/models/llama.h"
#include "core/profiler/profiler.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/matmul.h"
#include "mini_infer/ops/position_embedding.h"

namespace mtensor {
namespace {

// 保留 HF 的模块层级，让 named_parameters() 直接生成 safetensors 的权重名。
class ModuleGroup : public Module {
public:
    ModuleGroup(const char* name, Dtype dtype)
        : Module(name, {}, dtype) {}
    using Module::register_module;
};

} // namespace

class LlamaMLP : public Module {
public:
    LlamaMLP(const LlamaConfig& config, Device device)
        : Module("LlamaMLP", {}, config.dtype) {
        const int hidden = config.channels;
        const int intermediate = config.intermediate_size;
        gate_ = register_module("gate_proj", std::make_shared<Linear>(hidden, intermediate, false, device, dtype()));
        up_ = register_module("up_proj", std::make_shared<Linear>(hidden, intermediate, false, device, dtype()));
        down_ = register_module("down_proj", std::make_shared<Linear>(intermediate, hidden, false, device, dtype()));
    }

    Tensor forward(const Tensor& x) override {
        const auto gate = gate_->forward(x);
        const auto up = up_->forward(x);
        return down_->forward(swiglu(gate, up));
    }

private:
    std::shared_ptr<Linear> gate_, up_, down_;
};

class LlamaDecoderLayer : public Module {
public:
    LlamaDecoderLayer(const LlamaConfig& config, int layer, Device device)
        : Module("LlamaDecoderLayer", {}, config.dtype), layer_(layer) {
        const int hidden = config.channels;
        const int q_dim = config.heads * config.head_dim;
        const int kv_dim = config.kv_width();
        input_norm_ = register_module("input_layernorm", std::make_shared<RMSNorm>(hidden, config.rms_norm_eps, device, dtype()));
        post_norm_ = register_module("post_attention_layernorm", std::make_shared<RMSNorm>(hidden, config.rms_norm_eps, device, dtype()));
        auto attn = register_module("self_attn", std::make_shared<ModuleGroup>("LlamaAttention", dtype()));
        q_ = attn->register_module("q_proj", std::make_shared<Linear>(hidden, q_dim, false, device, dtype()));
        k_ = attn->register_module("k_proj", std::make_shared<Linear>(hidden, kv_dim, false, device, dtype()));
        v_ = attn->register_module("v_proj", std::make_shared<Linear>(hidden, kv_dim, false, device, dtype()));
        o_ = attn->register_module("o_proj", std::make_shared<Linear>(q_dim, hidden, false, device, dtype()));
        mlp_ = register_module("mlp", std::make_shared<LlamaMLP>(config, device));
    }

    Tensor forward(const Tensor& x, const ModelInput& input, const LlamaConfig& config) {
        profile::Context layer(layer_);
        profile::Scope attention(profile::Tag::Attention);
        const auto normalized = input_norm_->forward(x);
        const auto& position_ids = input.position_ids(x.device());
        const auto [q, k] = packed_rope(q_->forward(normalized), k_->forward(normalized), config.heads,
                                        position_ids, config.rope_theta, config.rope_interleaved);
        const auto v = v_->forward(normalized);
        const auto h = x + o_->forward(paged_causal_attention(q, k, v, config.heads, input, layer_));
        attention.finish();
        profile::Scope mlp(profile::Tag::MLP);
        const auto mlp_input = post_norm_->forward(h);
        return h + mlp_->forward(mlp_input);
    }

private:
    int layer_;
    std::shared_ptr<RMSNorm> input_norm_, post_norm_;
    std::shared_ptr<Linear> q_, k_, v_, o_;
    std::shared_ptr<LlamaMLP> mlp_;
};

Llama::Llama(LlamaConfig model_config, Device device)
    : CausalLM("Llama", std::make_unique<LlamaConfig>(std::move(model_config))) {
    const auto& config = static_cast<const LlamaConfig&>(this->config());
    auto model = register_module("model", std::make_shared<ModuleGroup>("LlamaModel", dtype()));
    embed_tokens_ = model->register_module("embed_tokens", std::make_shared<Embedding>(config.vocab_size, config.channels, device, dtype()));
    auto layers = model->register_module("layers", std::make_shared<ModuleGroup>("DecoderLayers", dtype()));
    for (int i = 0; i < config.layers; ++i) {
        layers_.push_back(layers->register_module(std::to_string(i), std::make_shared<LlamaDecoderLayer>(config, i, device)));
    }
    norm_ = model->register_module("norm", std::make_shared<RMSNorm>(config.channels, config.rms_norm_eps, device, dtype()));
    if (!config.tie_word_embeddings) {
        lm_head_ = register_module("lm_head", std::make_shared<Linear>(config.channels, config.vocab_size, false, device, dtype()));
    }
}

Tensor Llama::forward(const ModelInput& input, bool last_only, Tensor* logits_out) {
    if (logits_out && EnableGrad()) throw std::invalid_argument("forward: logits_out requires NoGradGuard");
    profile::Scope trace(profile::Tag::Forward);
    const auto& config = static_cast<const LlamaConfig&>(this->config());
    auto x = embed_tokens_->forward(input.pack_ids(embed_tokens_->weight().device(), config.context_length));
    for (const auto& layer : layers_) x = layer->forward(x, input, config);
    if (last_only) x = last_token_rows(x, input);
    x = norm_->forward(x);
    profile::Scope head(profile::Tag::LMHead);
    if (logits_out) {
        // 独立的 LM Head 不带偏置，和共享词嵌入的路径一样直接投影。
        const auto& weight = lm_head_ ? lm_head_->weight() : embed_tokens_->weight();
        return matmul_out(x, weight.transpose(0, 1), *logits_out);
    }
    return lm_head_ ? lm_head_->forward(x) : x.matmul(embed_tokens_->weight().transpose(0, 1));
}

} // namespace mtensor
