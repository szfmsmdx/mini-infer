#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_infer/ops/attention.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "core/runtime/memory.h"
#include "mini_infer/core/autograd/autograd.h"
#include "mini_infer/core/tensor/tensor.h"
#include "mini_infer/inference/model_input.h"
#include "ops/common/attention_shape.h"
#include "ops/common/input_checks.h"
#include "core/tensor/check.h"

namespace mtensor {

namespace {

constexpr std::initializer_list<Dtype> kAttentionDtypes = {Dtype::kFloat32, Dtype::kFloat16, Dtype::kBFloat16};

Dtype PagedAttentionOutputDtype(int head_dim, Dtype dtype) {
    // D64 在寄存器中完成 FP32 累加，直接写回 Q 的类型。通用内核用输出作 FP32 暂存。
    return head_dim == 64 ? dtype : Dtype::kFloat32;
}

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
    const auto dtype = item.block_table().dtype;
    // 块池可能在反向前复用。按原类型保存历史，V 从整页 K 之后开始，尾页也一样。
    const auto layer_offset_bytes = layer_offset * dtype_size(dtype);
    const auto row_bytes = channels * dtype_size(dtype);
    const auto cache_len = static_cast<int>(kv_len);
    AttentionCache cache{Tensor({cache_len, channels}, dtype, key.device()),
                         Tensor({cache_len, channels}, dtype, key.device()), cache_len};
    auto* k = static_cast<std::byte*>(cache.k.data_ptr());
    auto* v = static_cast<std::byte*>(cache.v.data_ptr());
    for (std::size_t start = 0; start < kv_len; start += block_size) {
        const auto* page = static_cast<const std::byte*>(item.block_addresses()[start / block_size]);
        const auto* block = page + layer_offset_bytes;
        const auto bytes = std::min(block_size, kv_len - start) * row_bytes;
        CopyBytes(k + start * row_bytes, key.device(), block, key.device(), bytes);
        CopyBytes(v + start * row_bytes, key.device(), block + block_size * row_bytes, key.device(), bytes);
    }
    return cache;
}

std::pair<PagedAttentionParams, Dtype> PreparePagedAttention(const Tensor& q, const Tensor& k, const Tensor& v,
                                                             int heads, const ModelInput& input, int layer,
                                                             bool record_grad) {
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
    if (input.kv_cache_dtype() != q.dtype() && input.kv_cache_dtype() != Dtype::kFloat32) {
        throw std::invalid_argument("paged_causal_attention cache must use the input dtype or FP32");
    }
    if (!input.block_addresses().empty() && input.kv_cache_device() != q.device()) {
        throw std::invalid_argument("paged_causal_attention KV cache and Q must be on the same device");
    }
    const auto block_size = input.validate_blocks(record_grad);
    const auto layer_offset = static_cast<std::size_t>(layer) * 2 * block_size * k.size(1);
    const auto& position_ids = input.position_ids(q.device());
    const auto [blocks, block_starts] = input.block_tables(q.device());
    const PagedAttentionParams params{
        blocks, block_starts, static_cast<const std::int32_t*>(position_ids.data_ptr()), block_size, layer_offset,
        static_cast<int>(input.batches().size()), input.max_kv_len(), input.has_history(),
        input.profile_block_size() != 0, input.kv_cache_dtype()};

    return {params, PagedAttentionOutputDtype(head_dim, q.dtype())};
}

void RunPagedAttention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                       const PagedAttentionParams& params, Tensor& output) {
    const Tensor packed_q = Packed(q), packed_k = Packed(k), packed_v = Packed(v);
    GetKernelTable().paged_causal_attention.call(q.device(), "paged_causal_attention",
                                                 packed_q, packed_k, packed_v, heads, params, output);
}

} // namespace

bool paged_causal_attention_needs_fp32_buffer(int head_dim, Dtype dtype) {
    if (head_dim <= 0) throw std::invalid_argument("paged_causal_attention: head_dim must be positive");
    CheckFloatingDtype(dtype, "paged_causal_attention: expected floating dtype");
    return PagedAttentionOutputDtype(head_dim, dtype) != dtype;
}

Tensor paged_causal_attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, int layer) {
    profile::Scope trace(profile::Tag::PagedCausalAttention);
    const bool record_grad = ShouldRecordGrad({&q, &k, &v}, q.dtype());
    const auto [params, kernel_dtype] = PreparePagedAttention(q, k, v, heads, input, layer, record_grad);
    Tensor output(q.shape(), kernel_dtype, q.device());
    RunPagedAttention(q, k, v, heads, params, output);
    if (output.dtype() != q.dtype()) output = output.to(q.dtype());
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
            node->history.push_back(SnapshotHistory(item, k, params.block_size, params.layer_offset));
        }
        output.set_grad_node(std::move(node));
    }
    return output;
}

Tensor& paged_causal_attention_out(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                                   const ModelInput& input, int layer, Tensor& out, Tensor* fp32_buffer) {
    profile::Scope trace(profile::Tag::PagedCausalAttention);
    CheckInferenceOutput(out, q.shape(), q.dtype(), q.device(), {&q, &k, &v},
                         "paged_causal_attention_out: invalid output buffer");
    const auto [params, kernel_dtype] = PreparePagedAttention(q, k, v, heads, input, layer, false);
    if (kernel_dtype == out.dtype()) {
        out.update_version();
        RunPagedAttention(q, k, v, heads, params, out);
        return out;
    }

    if (!fp32_buffer) throw std::invalid_argument("paged_causal_attention_out: missing FP32 scratch");
    CheckInferenceOutput(*fp32_buffer, q.shape(), kernel_dtype, q.device(), {&q, &k, &v, &out},
                         "paged_causal_attention_out: invalid FP32 scratch");
    fp32_buffer->update_version();
    RunPagedAttention(q, k, v, heads, params, *fp32_buffer);
    profile::Scope cast(profile::Tag::Cast);
    out.update_version();
    GetKernelTable().cast.call(q.device(), "paged_causal_attention_out", *fp32_buffer, out);
    return out;
}

} // namespace mtensor
