#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "mini_infer/nn/models/llama.h"
#include "core/profiler/profiler.h"
#include "inference/buffer_manager.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/ops/activation.h"
#include "mini_infer/ops/attention.h"
#include "mini_infer/ops/elementwise.h"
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

// 每批只切一次有效行。所有 DecoderLayer 串行使用同一组视图，层间只保留 hidden。
struct LlamaBuffers {
    Tensor hidden, residual, projection_buffer;
    Tensor q, k, v, attention_output, attention_fp32_buffer;
    Tensor gate_buffer, up_buffer;

    LlamaBuffers active_rows(int count) const {
        const auto rows = [count](const Tensor& buffer) {
            if (buffer.empty() || buffer.size(0) == count) return buffer;
            return buffer.narrow(0, 0, count);
        };
        const auto residual_rows = rows(residual);
        return {rows(hidden), residual_rows, rows(projection_buffer), rows(q), rows(k), rows(v),
                attention_output.empty() ? residual_rows : rows(attention_output),
                rows(attention_fp32_buffer), rows(gate_buffer), rows(up_buffer)};
    }
};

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
        return down_->forward(gate_up_swiglu(x, gate_->weight(), up_->weight()));
    }

    bool needs_up_buffer(const Tensor& input) const {
        return gate_up_swiglu_needs_up_buffer(input, gate_->weight(), up_->weight());
    }

    void forward_(Tensor& hidden, Tensor& gate_buffer, Tensor* up_buffer) {
        gate_up_swiglu_out(hidden, gate_->weight(), up_->weight(), gate_buffer, up_buffer);
        // gate 和 up 都已读完输入，down 投影可以覆盖原来的 hidden。
        down_->forward_out(gate_buffer, hidden);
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

    const LlamaMLP& mlp() const { return *mlp_; }

    void forward_out(LlamaBuffers& buffers, const ModelInput& input, const LlamaConfig& config) {
        profile::Context layer(layer_);
        profile::Scope attention(profile::Tag::Attention);
        auto& projection = buffers.projection_buffer;
        input_norm_->forward_out(buffers.hidden, projection);
        q_->forward_out(projection, buffers.q);
        k_->forward_out(projection, buffers.k);
        v_->forward_out(projection, buffers.v);
        packed_rope_(buffers.q, buffers.k, config.heads, input.position_ids(buffers.q.device()),
                     config.rope_theta, config.rope_interleaved);
        paged_causal_attention_out(buffers.q, buffers.k, buffers.v, config.heads, input, layer_, buffers.attention_output,
                                   buffers.attention_fp32_buffer.empty() ? nullptr : &buffers.attention_fp32_buffer);
        // Q/K/V 投影后归一化结果已读完，输出投影可以覆盖它。
        o_->forward_out(buffers.attention_output, projection);
        {
            profile::Scope add(profile::Tag::Add);
            add_out(buffers.hidden, projection, buffers.residual);
        }
        attention.finish();

        profile::Scope mlp_scope(profile::Tag::MLP);
        post_norm_->forward_out(buffers.residual, projection);
        mlp_->forward_(projection, buffers.gate_buffer, buffers.up_buffer.empty() ? nullptr : &buffers.up_buffer);
        profile::Scope add(profile::Tag::Add);
        add_out(buffers.residual, projection, buffers.hidden);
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
        profile::Scope mlp_scope(profile::Tag::MLP);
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

void Llama::prepare_buffers(BufferManager& manager, int max_tokens) {
    const auto& config = static_cast<const LlamaConfig&>(this->config());
    const int query_width = config.heads * config.head_dim;
    const int kv_width = config.kv_width();
    auto buffers = std::make_shared<LlamaBuffers>();
    buffers->hidden = manager.create_buffer("hidden", {max_tokens, config.channels}, dtype());
    buffers->residual = manager.create_buffer("residual", {max_tokens, config.channels}, dtype());
    buffers->projection_buffer = manager.create_buffer("projection", {max_tokens, config.channels}, dtype());

    buffers->q = manager.create_buffer("attn.q", {max_tokens, query_width}, dtype());
    buffers->k = manager.create_buffer("attn.k", {max_tokens, kv_width}, dtype());
    buffers->v = manager.create_buffer("attn.v", {max_tokens, kv_width}, dtype());
    // 输出投影读完 attention 后才写 residual，宽度相同的层可直接借用 residual。
    if (query_width != config.channels) {
        buffers->attention_output = manager.create_buffer("attn.output", {max_tokens, query_width}, dtype());
    }
    if (paged_causal_attention_needs_fp32_buffer(config.head_dim, dtype())) {
        buffers->attention_fp32_buffer = manager.create_buffer("attn.fp32", {max_tokens, query_width}, Dtype::kFloat32);
    }

    buffers->gate_buffer = manager.create_buffer("mlp.gate", {max_tokens, config.intermediate_size}, dtype());
    // 各层的权重地址可能不同。从第 0 行截取小批次保留对齐和步幅，只会减小行数。
    for (const auto& layer : layers_) {
        if (layer->mlp().needs_up_buffer(buffers->projection_buffer)) {
            buffers->up_buffer = manager.create_buffer("mlp.up", {max_tokens, config.intermediate_size}, dtype());
            break;
        }
    }
    buffers_ = std::move(buffers);
}

Tensor Llama::forward(const ModelInput& input, bool last_only, Tensor* logits_out) {
    if (logits_out && EnableGrad()) throw std::invalid_argument("forward: logits_out requires NoGradGuard");
    profile::Scope trace(profile::Tag::Forward);
    const auto& config = static_cast<const LlamaConfig&>(this->config());
    const auto device = embed_tokens_->weight().device();
    Tensor x;
    if (buffers_ && !EnableGrad() && buffers_->hidden.dtype() == dtype() && buffers_->hidden.device() == device) {
        const int tokens = input.cu_seqlens_q().back();
        if (tokens > buffers_->hidden.size(0)) throw std::length_error("Llama input exceeds buffer capacity");
        const auto ids = input.pack_ids(device, config.context_length);
        auto buffers = buffers_->active_rows(tokens);
        embed_tokens_->forward_out(ids, buffers.hidden);
        for (const auto& layer : layers_) layer->forward_out(buffers, input, config);
        // 最后一层已读完 residual，收集各请求的末行时可以覆盖它。
        const auto rows = last_only ? last_token_rows(buffers.hidden, input, &buffers.residual) : buffers.hidden;
        x = rows.size(0) == tokens ? buffers.projection_buffer : buffers.projection_buffer.narrow(0, 0, rows.size(0));
        norm_->forward_out(rows, x);
    } else {
        x = embed_tokens_->forward(input.pack_ids(device, config.context_length));
        for (const auto& layer : layers_) x = layer->forward(x, input, config);
        if (last_only) x = last_token_rows(x, input);
        x = norm_->forward(x);
    }
    profile::Scope head(profile::Tag::LMHead);
    if (logits_out) {
        // 独立的 LM Head 不带偏置，和共享词嵌入的路径一样直接投影。
        const auto& weight = lm_head_ ? lm_head_->weight() : embed_tokens_->weight();
        return matmul_out(x, weight.transpose(0, 1), *logits_out);
    }
    return lm_head_ ? lm_head_->forward(x) : x.matmul(embed_tokens_->weight().transpose(0, 1));
}

} // namespace mtensor
