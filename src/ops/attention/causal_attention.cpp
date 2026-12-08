#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mini_infer/ops/attention.h"
#include "backend/dispatch.h"
#include "inference/block_manager.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_input.h"
#include "ops/common/attention_shape.h"
#include "ops/common/input_checks.h"
#include "core/tensor/check.h"

namespace mtensor {

namespace {

class CausalAttentionNode : public AutogradNode {
public:
    int heads = 0;
    SavedTensor saved_inputs[3];
    SavedTensor saved_softmax_prob;
    Tensor saved_k_cache;
    Tensor saved_v_cache;

    std::vector<Tensor> backward(const Tensor& output_grad) override {
        const Tensor q = saved_inputs[0].unpack("causal_attention Q");
        const Tensor k = saved_inputs[1].unpack("causal_attention K");
        const Tensor v = saved_inputs[2].unpack("causal_attention V");
        const Tensor prob = saved_softmax_prob.unpack("causal_attention softmax prob");
        const int cached_token_len = saved_k_cache.empty() ? 0 : saved_k_cache.size(0);
        Tensor dq(q.shape(), q.dtype(), q.device());
        Tensor dk(k.shape(), k.dtype(), k.device());
        Tensor dv(v.shape(), v.dtype(), v.device());
        // 一行 K/V 的梯度可能来自多行 Q，由 kernel 累加。
        dk.zero_();
        dv.zero_();
        const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
        const Tensor packed_grad = Packed(output_grad);
        GetKernelTable().causal_attention_backward.call(
            q.device(), "causal_attention backward", packed_q, packed_k, packed_v,
            heads, saved_k_cache, saved_v_cache, cached_token_len,
            prob, packed_grad, dq, dk, dv);
        return {dq, dk, dv};
    }
};

void CheckCache(const Tensor& q, const AttentionCache& cache, int num_tokens, int channels) {
    const auto& [k_cache, v_cache, cached_token_len] = cache;
    CheckFloatMatrix(k_cache, "causal_attention K cache must be a nonempty FP32 matrix");
    CheckFloatMatrix(v_cache, "causal_attention V cache must be a nonempty FP32 matrix");
    CheckSameShape(k_cache, v_cache, "causal_attention K and V caches must have the same shape");
    CheckSameDevice(q, k_cache, "causal_attention K cache and Q must be on the same device");
    CheckSameDevice(q, v_cache, "causal_attention V cache and Q must be on the same device");
    if (k_cache.size(1) != channels) {
        throw std::invalid_argument("causal_attention cache width must match Q");
    }
    const int capacity = k_cache.size(0);
    if (cached_token_len < 0 || cached_token_len > capacity || num_tokens > capacity - cached_token_len) {
        throw std::out_of_range("causal_attention input tokens do not fit in the KV cache");
    }
}

}  // namespace

Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                        AttentionCache& cache) {
    CheckFloatMatrix(q, "causal_attention Q must be a nonempty FP32 matrix");
    CheckNotEmpty(k, "causal_attention K must not be empty");
    CheckNotEmpty(v, "causal_attention V must not be empty");
    CheckSameShape(q, k, "causal_attention K and Q must have the same shape");
    CheckSameShape(q, v, "causal_attention V and Q must have the same shape");
    CheckSameDtype(q, k, "causal_attention K and Q must have the same dtype");
    CheckSameDtype(q, v, "causal_attention V and Q must have the same dtype");
    CheckSameDevice(q, k, "causal_attention K and Q must be on the same device");
    CheckSameDevice(q, v, "causal_attention V and Q must be on the same device");
    HeadWidth(q.size(1), heads);

    const int num_tokens = q.size(0);
    CheckCache(q, cache, num_tokens, q.size(1));

    auto& [k_cache, v_cache, cached_token_len] = cache;
    const int total_kv_len = cached_token_len + num_tokens;
    Tensor prob({heads, num_tokens, total_kv_len}, q.dtype(), q.device());
    Tensor output(q.shape(), q.dtype(), q.device());
    const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
    GetKernelTable().causal_attention.call(
        q.device(), "causal_attention", packed_q, packed_k, packed_v,
        heads, k_cache, v_cache, cached_token_len, prob, output);
    if (ShouldRecordGrad({&q, &k, &v}, output.dtype())) {
        auto node = std::make_shared<CausalAttentionNode>();
        node->record_inputs({q, k, v});
        node->heads = heads;
        node->saved_inputs[0] = SavedTensor(q);
        node->saved_inputs[1] = SavedTensor(k);
        node->saved_inputs[2] = SavedTensor(v);
        node->saved_softmax_prob = SavedTensor(prob, /*is_output=*/true);
        if (cached_token_len > 0) {
            // 反向需要前向读过的历史 KV；原缓存可能在反向前被复用。
            NogradNode no_grad;
            node->saved_k_cache = k_cache.narrow(0, 0, cached_token_len).clone();
            node->saved_v_cache = v_cache.narrow(0, 0, cached_token_len).clone();
        }
        output.set_grad_node(std::move(node));
    }
    {
        NogradNode no_grad;
        k_cache.narrow(0, cached_token_len, num_tokens).copy_(packed_k);
        v_cache.narrow(0, cached_token_len, num_tokens).copy_(packed_v);
    }
    return output;
}

Tensor paged_causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, int layer) {
    CheckFloatMatrix(q, "paged_causal_attention Q must be a nonempty FP32 matrix");
    CheckSameShape(q, k, "paged_causal_attention K and Q must have the same shape");
    CheckSameShape(q, v, "paged_causal_attention V and Q must have the same shape");
    CheckSameDtype(q, k, "paged_causal_attention K and Q must have the same dtype");
    CheckSameDtype(q, v, "paged_causal_attention V and Q must have the same dtype");
    CheckSameDevice(q, k, "paged_causal_attention K and Q must be on the same device");
    CheckSameDevice(q, v, "paged_causal_attention V and Q must be on the same device");
    HeadWidth(q.size(1), heads);

    if (q.size(0) != input.cu_seqlens_q().back()) {
        throw std::invalid_argument("paged_causal_attention input must match the Q rows");
    }
    if (layer < 0) throw std::out_of_range("KV cache layer is out of range");
    const auto page_size = Block::block_size();
    if (page_size == 0) throw std::logic_error("Initialize the KV block pool before paged attention");
    const auto layer_offset = static_cast<std::size_t>(layer) * 2 * page_size * q.size(1);
    std::unordered_map<float*, bool> page_uses;
    for (const auto& item : input.batches()) {
        const auto& block_addresses = item.block_addresses();
        const auto total_len = item.kv_len() + item.num_input_tokens();
        const auto needed_pages = (total_len - 1) / page_size + 1;
        if (block_addresses.size() < needed_pages) {
            throw std::out_of_range("KV block table does not cover the input tokens");
        }

        // 本轮可能接着写半满块；只有完整的历史块可以共享。
        const auto first_writable_page = item.kv_len() / page_size;
        for (std::size_t page = 0; page < needed_pages; ++page) {
            auto* block_address = block_addresses[page];
            const bool writable = page >= first_writable_page;
            const auto [previous, inserted] = page_uses.emplace(block_address, writable);
            if (!inserted && (writable || previous->second)) {
                throw std::invalid_argument("Model input cannot share a writable KV block");
            }
        }
    }

    Tensor output(q.shape(), q.dtype(), q.device());
    const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
    GetKernelTable().paged_causal_attention.call(q.device(), "paged_causal_attention",
                                                 packed_q, packed_k, packed_v, heads, input, page_size, layer_offset, output);
    return output;
}

}  // namespace mtensor
