#include <cstddef>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "mini_infer/ops/attention.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/dispatch.h"
#include "mini_infer/inference/model_input.h"
#include "core/runtime/cuda_check.h"
#include "core/runtime/memory.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

unsigned int Blocks(std::size_t count) {
    return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
}

template <typename T>
using CUDAFloat = std::conditional_t<std::is_same_v<T, Float16>, __half,
                                     std::conditional_t<std::is_same_v<T, BFloat16>, __nv_bfloat16, float>>;

template <typename T, typename U>
__device__ float Dot(const T* a, const U* b, int width, std::size_t b_stride = 1) {
    float sum = 0.0f;
    for (int i = 0; i < width; ++i) {
        sum += static_cast<float>(a[i]) * static_cast<float>(b[i * b_stride]);
    }
    return sum;
}

__device__ float Maximum(const float* row, int width) {
    float maximum = row[0];
    for (int i = 1; i < width; ++i) {
        maximum = fmaxf(maximum, row[i]);
    }
    return maximum;
}

// 每个线程计算一个注意力头的一行 Q。
template <typename T, typename CacheT>
__global__ void CausalAttentionKernel(const T* q, const T* k, const T* v,
                                      const CacheT* k_cache, const CacheT* v_cache,
                                      std::size_t k_cache_row_stride, std::size_t k_cache_col_stride,
                                      std::size_t v_cache_row_stride, std::size_t v_cache_col_stride,
                                      int query_len, int channels, int kv_channels, int heads, int cached_token_len,
                                      float* prob, T* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int head = static_cast<int>(i / query_len);
    if (head >= heads) return;
    const int row = static_cast<int>(i % query_len);
    const int total_kv_len = cached_token_len + query_len;
    const int visible_kv_len = cached_token_len + row + 1;
    const int head_width = channels / heads;
    const int head_start = head * head_width;
    const int kv_start = (head / (channels / kv_channels)) * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    const std::size_t offset = static_cast<std::size_t>(row) * channels + head_start;
    float* prob_row = prob + i * total_kv_len;

    // 注意力得分：先读缓存里的 K，再读本轮截至当前位置的 K。
    for (int key = 0; key < visible_kv_len; ++key) {
        const float dot = key < cached_token_len
                              ? Dot(q + offset, k_cache + static_cast<std::size_t>(key) * k_cache_row_stride + kv_start * k_cache_col_stride,
                                    head_width, k_cache_col_stride)
                              : Dot(q + offset, k + static_cast<std::size_t>(key - cached_token_len) * kv_channels + kv_start, head_width);
        prob_row[key] = dot * scale;
    }

    // Softmax：只归一化可见位置，被 mask 的列写为 0。
    const float maximum = Maximum(prob_row, visible_kv_len);
    float denominator = 0.0f;
    for (int key = 0; key < visible_kv_len; ++key) {
        prob_row[key] = expf(prob_row[key] - maximum);
        denominator += prob_row[key];
    }
    for (int key = 0; key < visible_kv_len; ++key) {
        prob_row[key] /= denominator;
    }
    for (int key = visible_kv_len; key < total_kv_len; ++key) {
        prob_row[key] = 0.0f;
    }

    // 输出：用 softmax 权重对历史和本轮的 V 加权求和。
    for (int col = 0; col < head_width; ++col) {
        float sum = 0;
        for (int key = 0; key < cached_token_len; ++key) {
            const auto index = static_cast<std::size_t>(key) * v_cache_row_stride + (kv_start + col) * v_cache_col_stride;
            sum += prob_row[key] * static_cast<float>(v_cache[index]);
        }
        for (int key = 0; key <= row; ++key) {
            const auto index = static_cast<std::size_t>(key) * kv_channels + kv_start + col;
            sum += prob_row[cached_token_len + key] * static_cast<float>(v[index]);
        }
        output[offset + col] = static_cast<T>(sum);
    }
}

// 先按 Q 行计算 dScore 和 dQ，再按 KV 元素汇总各 Q 行、各组内头的贡献。
template <typename T, typename CacheT>
__global__ void CausalAttentionGradKernel(const T* k, const T* v, const CacheT* k_cache, const CacheT* v_cache,
                                          int query_len, int channels, int kv_channels, int heads, int cached_token_len,
                                          const float* prob, const T* output_grad, float* score_grad, T* dq) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(heads) * query_len) return;
    const int head = static_cast<int>(i / query_len);
    const int row = static_cast<int>(i % query_len);
    const int total_kv_len = cached_token_len + query_len;
    const int visible = cached_token_len + row + 1;
    const int head_width = channels / heads;
    const int kv_start = (head / (channels / kv_channels)) * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    const auto offset = static_cast<std::size_t>(row) * channels + head * head_width;
    const T* grad_row = output_grad + offset;
    const float* p = prob + i * total_kv_len;
    float* ds = score_grad + i * total_kv_len;
    float weighted_dp = 0;
    for (int key = 0; key < visible; ++key) {
        const float dp = key < cached_token_len
                             ? Dot(grad_row, v_cache + static_cast<std::size_t>(key) * kv_channels + kv_start, head_width)
                             : Dot(grad_row, v + static_cast<std::size_t>(key - cached_token_len) * kv_channels + kv_start, head_width);
        ds[key] = dp;
        weighted_dp += p[key] * dp;
    }
    for (int key = 0; key < visible; ++key) ds[key] = scale * p[key] * (ds[key] - weighted_dp);
    for (int col = 0; col < head_width; ++col) {
        float sum = 0;
        for (int key = 0; key < cached_token_len; ++key) {
            sum += ds[key] * static_cast<float>(k_cache[static_cast<std::size_t>(key) * kv_channels + kv_start + col]);
        }
        for (int key = 0; key <= row; ++key) {
            sum += ds[cached_token_len + key] * static_cast<float>(k[static_cast<std::size_t>(key) * kv_channels + kv_start + col]);
        }
        dq[offset + col] = static_cast<T>(sum);
    }
}

template <typename T>
__global__ void CausalAttentionKVGradKernel(const T* q, const T* output_grad, const float* prob, const float* score_grad,
                                            int query_len, int channels, int kv_channels, int heads, int cached_token_len,
                                            T* dk, T* dv) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::size_t>(query_len) * kv_channels) return;
    const int key = static_cast<int>(i / kv_channels);
    const int col = static_cast<int>(i % kv_channels);
    const int head_width = channels / heads;
    const int group_size = channels / kv_channels;
    const int first_head = (col / head_width) * group_size;
    const int total_kv_len = cached_token_len + query_len;
    float dk_sum = 0, dv_sum = 0;
    for (int head = first_head; head < first_head + group_size; ++head) {
        const int q_col = head * head_width + col % head_width;
        for (int row = key; row < query_len; ++row) {
            const auto pos = (static_cast<std::size_t>(head) * query_len + row) * total_kv_len + cached_token_len + key;
            const auto offset = static_cast<std::size_t>(row) * channels + q_col;
            dk_sum += score_grad[pos] * static_cast<float>(q[offset]);
            dv_sum += prob[pos] * static_cast<float>(output_grad[offset]);
        }
    }
    dk[i] = static_cast<T>(dk_sum);
    dv[i] = static_cast<T>(dv_sum);
}

__device__ float* BlockRow(float* const* block_addresses, std::size_t block_size, int channels,
                           std::size_t layer_offset, std::size_t block_start, std::size_t position) {
    return block_addresses[block_start + position / block_size] + layer_offset + (position % block_size) * channels;
}

template <typename T>
__global__ void WriteBlockKV(const T* k, const T* v, float* const* block_addresses, const BlockQuery* block_queries,
                             std::size_t block_size, std::size_t layer_offset, int channels, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto block_query = block_queries[i / channels];
    auto* dst = BlockRow(block_addresses, block_size, channels, layer_offset, block_query.block_start, block_query.position) + i % channels;
    dst[0] = k[i];
    dst[block_size * channels] = v[i];
}

// 每线程计算一个 query head；在线 softmax 不需要分配整张注意力矩阵。
template <typename T>
__global__ void PagedCausalAttentionKernel(const T* q, float* const* block_addresses, const BlockQuery* block_queries,
                                           std::size_t block_size, std::size_t layer_offset, int channels, int kv_channels, int heads,
                                           std::size_t rows, float* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto block_query = block_queries[i / heads];
    const int head_width = channels / heads;
    const auto head_offset = ((i % heads) / (channels / kv_channels)) * head_width;
    const auto* q_row = q + i * head_width;
    auto* out = output + i * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    float maximum = -CUDART_INF_F;
    float denominator = 0.0f;
    for (int col = 0; col < head_width; ++col) out[col] = 0.0f;
    for (std::size_t pos = 0; pos <= block_query.position; ++pos) {
        const auto* key = BlockRow(block_addresses, block_size, kv_channels, layer_offset, block_query.block_start, pos) + head_offset;
        const auto* value = key + block_size * kv_channels;
        const float score = Dot(q_row, key, head_width) * scale;
        const float next_max = fmaxf(maximum, score);
        const float previous_scale = expf(maximum - next_max);
        const float weight = expf(score - next_max);
        denominator = denominator * previous_scale + weight;
        for (int col = 0; col < head_width; ++col) out[col] = out[col] * previous_scale + weight * value[col];
        maximum = next_max;
    }
    for (int col = 0; col < head_width; ++col) out[col] /= denominator;
}

}  // namespace

void CausalAttentionCUDA(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                         const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                         Tensor& prob, Tensor& output) {
    /*
    q, k, v:          [S_q, D]
    k_cache, v_cache:  [S_max, D]
    prob:             [H, S_q, S_kv]
    output:           [S_q, D]

    S_q: 本轮 token 数；S_max: 缓存容量；S_kv = cached_token_len + S_q。
    H: 注意力头数；D: 总通道数（每头 D / H）。
    这里一次算一条序列，只接收 [L, S_max, D] 中本层的缓存。
    */
    const std::size_t rows = static_cast<std::size_t>(q.size(0)) * heads;
    DispatchAttentionDtypes(q.dtype(), k_cache.dtype(), [&](auto input_tag, auto cache_tag) {
        using T = CUDAFloat<typename decltype(input_tag)::type>;
        using CacheT = CUDAFloat<typename decltype(cache_tag)::type>;
        CausalAttentionKernel<<<Blocks(rows), kThreads>>>(
            static_cast<const T*>(q.data_ptr()), static_cast<const T*>(k.data_ptr()), static_cast<const T*>(v.data_ptr()),
            static_cast<const CacheT*>(k_cache.data_ptr()), static_cast<const CacheT*>(v_cache.data_ptr()),
            k_cache.stride()[0], k_cache.stride()[1], v_cache.stride()[0], v_cache.stride()[1],
            q.size(0), q.size(1), k.size(1), heads, cached_token_len,
            static_cast<float*>(prob.data_ptr()), static_cast<T*>(output.data_ptr()));
    });
    CUDA_CHECK(cudaGetLastError());
}

void CausalAttentionGradCUDA(const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                             const Tensor& k_cache, const Tensor& v_cache, int cached_token_len,
                             const Tensor& prob, const Tensor& output_grad,
                             Tensor& dq, Tensor& dk, Tensor& dv) {
    /*
    q, k, v, output_grad:  [S_q, D]
    dq, dk, dv:            [S_q, D]
    k_cache, v_cache:      [S_hist, D]（前向保存的连续历史前缀）
    prob:                  [H, S_q, S_kv]，S_kv = S_hist + S_q
    */
    const std::size_t rows = static_cast<std::size_t>(q.size(0)) * heads;
    Tensor score_grad(prob.shape(), Dtype::kFloat32, q.device());
    auto* ds = static_cast<float*>(score_grad.data_ptr());
    const auto* p = static_cast<const float*>(prob.data_ptr());
    DispatchAttentionDtypes(q.dtype(), k_cache.dtype(), [&](auto input_tag, auto cache_tag) {
        using T = CUDAFloat<typename decltype(input_tag)::type>;
        using CacheT = CUDAFloat<typename decltype(cache_tag)::type>;
        const auto* grad = static_cast<const T*>(output_grad.data_ptr());
        CausalAttentionGradKernel<<<Blocks(rows), kThreads>>>(
            static_cast<const T*>(k.data_ptr()), static_cast<const T*>(v.data_ptr()),
            static_cast<const CacheT*>(k_cache.data_ptr()), static_cast<const CacheT*>(v_cache.data_ptr()),
            q.size(0), q.size(1), k.size(1), heads, cached_token_len, p, grad, ds, static_cast<T*>(dq.data_ptr()));
        CUDA_CHECK(cudaGetLastError());
        CausalAttentionKVGradKernel<<<Blocks(k.numel()), kThreads>>>(
            static_cast<const T*>(q.data_ptr()), grad, p, ds, q.size(0), q.size(1), k.size(1),
            heads, cached_token_len, static_cast<T*>(dk.data_ptr()), static_cast<T*>(dv.data_ptr()));
    });
    CUDA_CHECK(cudaGetLastError());
}

void PagedCausalAttentionCUDA(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                              Tensor& output) {
    const auto& block_addresses = input.block_addresses();
    const auto& block_queries = input.block_queries();
    auto block_count = block_addresses.size();
    if (input.profile_block_size()) {
        // 无 KV 试跑只需要为块地址表预留显存。
        for (const auto& item : input.batches()) {
            block_count += (item.kv_len() + item.num_input_tokens() - 1) / block_size + 1;
        }
    }
    const auto block_table_bytes = block_count * sizeof(float*);
    const auto block_query_bytes = block_queries.size() * sizeof(BlockQuery);
    const auto& allocator = GetAllocator(Device::kCUDA);
    const auto device_block_addresses = allocator.allocate(block_table_bytes);
    const auto device_block_queries = allocator.allocate(block_query_bytes);
    if (input.profile_block_size()) {
        CUDA_CHECK(cudaMemsetAsync(output.data_ptr(), 0, output.nbytes(), nullptr));
        return;
    }

    CopyBytes(device_block_addresses.get(), Device::kCUDA, block_addresses.data(), Device::kCPU, block_table_bytes);
    CopyBytes(device_block_queries.get(), Device::kCUDA, block_queries.data(), Device::kCPU, block_query_bytes);
    const auto* block_table = static_cast<float* const*>(device_block_addresses.get());
    const auto* block_query_table = static_cast<const BlockQuery*>(device_block_queries.get());
    const auto rows = block_queries.size() * heads;
    DispatchFloatingDtypes(q.dtype(), [&](auto tag) {
        using T = CUDAFloat<typename decltype(tag)::type>;
        const auto* queries = static_cast<const T*>(q.data_ptr());
        const auto* keys = static_cast<const T*>(k.data_ptr());
        const auto* values = static_cast<const T*>(v.data_ptr());
        WriteBlockKV<<<Blocks(k.numel()), kThreads>>>(keys, values, block_table, block_query_table,
                                                      block_size, layer_offset, k.size(1), k.numel());
        CUDA_CHECK(cudaGetLastError());
        PagedCausalAttentionKernel<<<Blocks(rows), kThreads>>>(
            queries, block_table, block_query_table, block_size, layer_offset, q.size(1), k.size(1),
            heads, rows, static_cast<float*>(output.data_ptr()));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace mtensor
