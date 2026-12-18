#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mini_infer/ops/attention.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "core/runtime/memory.h"
#include "inference/block_manager.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_input.h"
#include "ops/common/attention_shape.h"
#include "ops/common/input_checks.h"
#include "core/tensor/check.h"

namespace mtensor {

namespace {

constexpr std::initializer_list<Dtype> kAttentionDtypes = {Dtype::kFloat32, Dtype::kFloat16, Dtype::kBFloat16};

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
        const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
        const Tensor packed_grad = Packed(output_grad);
        GetKernelTable().causal_attention_backward.call(
            q.device(), "causal_attention backward", packed_q, packed_k, packed_v,
            heads, saved_k_cache, saved_v_cache, cached_token_len,
            prob, packed_grad, dq, dk, dv);
        return {dq, dk, dv};
    }
};

class PagedCausalAttentionNode : public AutogradNode {
public:
    int heads = 0;
    SavedTensor saved_inputs[3];
    std::vector<int> offsets;
    std::vector<AttentionCache> history;

    std::vector<Tensor> backward(const Tensor& output_grad) override {
        const Tensor q = Packed(saved_inputs[0].unpack("paged attention Q"));
        const Tensor k = Packed(saved_inputs[1].unpack("paged attention K"));
        const Tensor v = Packed(saved_inputs[2].unpack("paged attention V"));
        const Tensor grad = Packed(output_grad);
        Tensor dq(q.shape(), q.dtype(), q.device());
        Tensor dk(k.shape(), k.dtype(), k.device());
        Tensor dv(v.shape(), v.dtype(), v.device());

        const auto& kernels = GetKernelTable();
        for (std::size_t i = 0; i < history.size(); ++i) {
            const int start = offsets[i];
            const int count = offsets[i + 1] - start;
            const auto query = q.narrow(0, start, count);
            const auto key = k.narrow(0, start, count);
            const auto value = v.narrow(0, start, count);
            const auto& cache = history[i];
            const int kv_len = cache.cached_token_len;
            // 零历史长度时内核不会读取缓存，传当前 K/V 以提供有效的矩阵布局。
            const auto& k_cache = kv_len == 0 ? key : cache.k;
            const auto& v_cache = kv_len == 0 ? value : cache.v;

            // 分页前向不保存 softmax 矩阵，反向按序列重算并复用现有梯度内核。
            Tensor prob({heads, count, kv_len + count}, Dtype::kFloat32, q.device());
            Tensor scratch(query.shape(), q.dtype(), q.device());
            kernels.causal_attention.call(q.device(), "paged attention recompute", query, key, value,
                                          heads, k_cache, v_cache, kv_len, prob, scratch);
            auto query_grad = dq.narrow(0, start, count);
            auto key_grad = dk.narrow(0, start, count);
            auto value_grad = dv.narrow(0, start, count);
            kernels.causal_attention_backward.call(q.device(), "paged attention backward", query, key, value,
                                                   heads, k_cache, v_cache, kv_len, prob,
                                                   grad.narrow(0, start, count), query_grad, key_grad, value_grad);
        }
        return {dq, dk, dv};
    }
};

AttentionCache SnapshotHistory(const ModelInputItem& item, const Tensor& key,
                               std::size_t block_size, std::size_t layer_offset) {
    const auto kv_len = item.kv_len();
    if (kv_len == 0) return {{}, {}, 0};

    const auto channels = key.size(1);
    const auto block_elements = block_size * channels;
    const auto cache_len = static_cast<int>(kv_len);
    AttentionCache cache{Tensor({cache_len, channels}, Dtype::kFloat32, key.device()),
                         Tensor({cache_len, channels}, Dtype::kFloat32, key.device()), cache_len};
    auto* k = static_cast<float*>(cache.k.data_ptr());
    auto* v = static_cast<float*>(cache.v.data_ptr());
    for (std::size_t start = 0; start < kv_len; start += block_size) {
        const auto* block = item.block_addresses()[start / block_size] + layer_offset;
        const auto bytes = std::min(block_size, kv_len - start) * channels * sizeof(float);
        CopyBytes(k + start * channels, key.device(), block, key.device(), bytes);
        CopyBytes(v + start * channels, key.device(), block + block_elements, key.device(), bytes);
    }
    return cache;
}

void CheckCache(const Tensor& q, const AttentionCache& cache, int num_tokens, int channels) {
    const auto& [k_cache, v_cache, cached_token_len] = cache;
    CheckFloatMatrix(k_cache, "causal_attention K cache must be a nonempty floating-point matrix", kAttentionDtypes);
    CheckFloatMatrix(v_cache, "causal_attention V cache must be a nonempty floating-point matrix", kAttentionDtypes);
    CheckSameDtype(k_cache, v_cache, "causal_attention K and V cache dtypes must match");
    if (k_cache.dtype() != q.dtype() && k_cache.dtype() != Dtype::kFloat32) {
        throw std::invalid_argument("causal_attention cache must use the input dtype or FP32");
    }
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
    profile::Scope trace(profile::Tag::CausalAttention);
    CheckFloatMatrix(q, "causal_attention Q must be a nonempty floating-point matrix", kAttentionDtypes);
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
    Tensor prob({heads, num_tokens, total_kv_len}, Dtype::kFloat32, q.device());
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
        k_cache.narrow(0, cached_token_len, num_tokens).copy_(packed_k.to(k_cache.dtype()));
        v_cache.narrow(0, cached_token_len, num_tokens).copy_(packed_v.to(v_cache.dtype()));
    }
    return output;
}

Tensor paged_causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, int layer) {
    profile::Scope trace(profile::Tag::PagedCausalAttention);
    CheckFloatMatrix(q, "paged_causal_attention Q must be a nonempty floating-point matrix", kAttentionDtypes);
    CheckFloatMatrix(k, "paged_causal_attention K must be a nonempty floating-point matrix", kAttentionDtypes);
    CheckSameDtype(q, k, "paged_causal_attention K and Q must have the same dtype");
    CheckSameShape(k, v, "paged_causal_attention K and V must have the same shape");
    const int head_dim = HeadWidth(q.size(1), heads);
    if (q.size(0) != k.size(0) || k.size(1) % head_dim != 0 || q.size(1) % k.size(1) != 0) {
        throw std::invalid_argument("Paged attention requires equal token counts, head widths and whole Q groups");
    }
    CheckSameDtype(q, v, "paged_causal_attention V and Q must have the same dtype");
    CheckSameDevice(q, k, "paged_causal_attention K and Q must be on the same device");
    CheckSameDevice(q, v, "paged_causal_attention V and Q must be on the same device");

    if (q.size(0) != input.cu_seqlens_q().back()) {
        throw std::invalid_argument("paged_causal_attention input must match the Q rows");
    }
    if (layer < 0) throw std::out_of_range("KV cache layer is out of range");
    const auto profile_block_size = input.profile_block_size();
    const auto block_size = profile_block_size ? profile_block_size : Block::block_size();
    if (block_size == 0) throw std::logic_error("Initialize the KV block pool before paged attention");
    const auto layer_offset = static_cast<std::size_t>(layer) * 2 * block_size * k.size(1);
    const bool record_grad = ShouldRecordGrad({&q, &k, &v}, q.dtype());
    if (!profile_block_size) {
        std::unordered_map<float*, bool> readable;
        for (const auto& item : input.batches()) {
            const auto& block_addresses = item.block_addresses();
            const auto total_len = item.kv_len() + item.num_input_tokens();
            const auto needed_blocks = (total_len - 1) / block_size + 1;
            if (block_addresses.size() < needed_blocks) {
                throw std::out_of_range("KV block table does not cover the input tokens");
            }

            // CPU 按入批顺序执行，CUDA 先写全批 KV 再读。推理时前序 prefill 写满的块
            // 可供后续请求只读；半块不能共享，也不能先读后写或有多个写入者。
            const auto first_writable_block = item.kv_len() / block_size;
            for (std::size_t block = 0; block < needed_blocks; ++block) {
                auto* block_address = block_addresses[block];
                const bool writable = block >= first_writable_block;
                const bool shareable = !writable || (!record_grad && item.is_prefill() && block < total_len / block_size);
                const auto [previous, inserted] = readable.emplace(block_address, shareable);
                if (!inserted && (writable || !previous->second)) {
                    throw std::invalid_argument("Invalid read/write order for a shared KV block");
                }
            }
        }
    }

    // 在线 softmax 用 FP32 累加，结束后再把输出转成 Q 的 dtype。
    Tensor output(q.shape(), Dtype::kFloat32, q.device());
    const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
    GetKernelTable().paged_causal_attention.call(q.device(), "paged_causal_attention",
                                                 packed_q, packed_k, packed_v, heads, input, block_size, layer_offset, output);
    output = output.to(q.dtype());
    if (record_grad) {
        auto node = std::make_shared<PagedCausalAttentionNode>();
        node->record_inputs({q, k, v});
        node->heads = heads;
        node->saved_inputs[0] = SavedTensor(q);
        node->saved_inputs[1] = SavedTensor(k);
        node->saved_inputs[2] = SavedTensor(v);
        node->offsets = input.cu_seqlens_q();
        node->history.reserve(input.batches().size());
        for (const auto& item : input.batches()) {
            node->history.push_back(SnapshotHistory(item, k, block_size, layer_offset));
        }
        output.set_grad_node(std::move(node));
    }
    return output;
}

}  // namespace mtensor
