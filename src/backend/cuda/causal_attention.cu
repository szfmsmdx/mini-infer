#include <cstddef>
#include <vector>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "mini_infer/ops/attention.h"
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

__device__ float Dot(const float* a, const float* b, int width, std::size_t b_stride = 1) {
    float sum = 0.0f;
    for (int i = 0; i < width; ++i) {
        sum += a[i] * b[i * b_stride];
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
__global__ void CausalAttentionKernel(const float* q, const float* k, const float* v,
                                      const float* k_cache, const float* v_cache,
                                      std::size_t k_cache_row_stride, std::size_t k_cache_col_stride,
                                      std::size_t v_cache_row_stride, std::size_t v_cache_col_stride,
                                      int query_len, int channels, int heads, int cached_token_len,
                                      float* prob, float* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int head = static_cast<int>(i / query_len);
    if (head >= heads) return;
    const int row = static_cast<int>(i % query_len);
    const int total_kv_len = cached_token_len + query_len;
    const int visible_kv_len = cached_token_len + row + 1;
    const int head_width = channels / heads;
    const int head_start = head * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    const std::size_t offset = static_cast<std::size_t>(row) * channels + head_start;
    float* prob_row = prob + i * total_kv_len;

    // 注意力得分：先读缓存里的 K，再读本轮截至当前位置的 K。
    for (int key = 0; key < visible_kv_len; ++key) {
        const bool from_cache = key < cached_token_len;
        const std::size_t col_stride = from_cache ? k_cache_col_stride : 1;
        const float* k_row = from_cache
                                 ? k_cache + static_cast<std::size_t>(key) * k_cache_row_stride + head_start * col_stride
                                 : k + static_cast<std::size_t>(key - cached_token_len) * channels + head_start;
        prob_row[key] = Dot(q + offset, k_row, head_width, col_stride) * scale;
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
    float* output_row = output + offset;
    for (int col = 0; col < head_width; ++col) {
        output_row[col] = 0.0f;
    }
    for (int key = 0; key < visible_kv_len; ++key) {
        const bool from_cache = key < cached_token_len;
        const std::size_t col_stride = from_cache ? v_cache_col_stride : 1;
        const float* v_row = from_cache
                                 ? v_cache + static_cast<std::size_t>(key) * v_cache_row_stride + head_start * col_stride
                                 : v + static_cast<std::size_t>(key - cached_token_len) * channels + head_start;
        for (int col = 0; col < head_width; ++col) {
            output_row[col] += prob_row[key] * v_row[col * col_stride];
        }
    }
}

__global__ void CausalAttentionGradKernel(const float* q, const float* k, const float* v,
                                          const float* k_cache, const float* v_cache,
                                          int query_len, int channels, int heads, int cached_token_len,
                                          const float* prob, const float* output_grad,
                                          float* dq, float* dk, float* dv) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int head = static_cast<int>(i / query_len);
    if (head >= heads) return;
    const int row = static_cast<int>(i % query_len);
    const int total_kv_len = cached_token_len + query_len;
    const int visible_kv_len = cached_token_len + row + 1;
    const int head_width = channels / heads;
    const int head_start = head * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    const std::size_t offset = static_cast<std::size_t>(row) * channels + head_start;
    const float* grad_row = output_grad + offset;
    const float* prob_row = prob + i * total_kv_len;

    // V 加权求和的反向：计算 Softmax 所需的 sum(P * dP)，其中 dP = dOutput · V。
    float weighted_prob_grad = 0.0f;
    for (int key = 0; key < visible_kv_len; ++key) {
        const bool from_cache = key < cached_token_len;
        const int value_row = from_cache ? key : key - cached_token_len;
        const std::size_t kv_offset = static_cast<std::size_t>(value_row) * channels + head_start;
        const float* v_row = (from_cache ? v_cache : v) + kv_offset;
        weighted_prob_grad += prob_row[key] * Dot(grad_row, v_row, head_width);
    }

    // Softmax 和点积的反向：所有可见 K 都参与 dQ。
    float* dq_row = dq + offset;
    for (int col = 0; col < head_width; ++col) {
        dq_row[col] = 0.0f;
    }
    for (int key = 0; key < visible_kv_len; ++key) {
        const bool from_cache = key < cached_token_len;
        const int key_row = from_cache ? key : key - cached_token_len;
        const std::size_t kv_offset = static_cast<std::size_t>(key_row) * channels + head_start;
        const float* k_row = (from_cache ? k_cache : k) + kv_offset;
        const float* v_row = (from_cache ? v_cache : v) + kv_offset;
        const float weight = prob_row[key];
        const float prob_grad = Dot(grad_row, v_row, head_width);
        const float dot_grad = (weight * scale) * (prob_grad - weighted_prob_grad);
        for (int col = 0; col < head_width; ++col) {
            dq_row[col] += dot_grad * k_row[col];
        }

        // 只写本轮 K/V；多个 Q 线程可能累加到同一行，用 atomicAdd。
        if (from_cache) continue;
        for (int col = 0; col < head_width; ++col) {
            atomicAdd(dk + kv_offset + col, dot_grad * q[offset + col]);
            atomicAdd(dv + kv_offset + col, weight * grad_row[col]);
        }
    }
}

struct PagedQuery {
    std::size_t page_start;
    std::size_t position;
};

__device__ float* PageRow(float* const* pages, std::size_t block_size, int channels,
                          std::size_t page_start, std::size_t position) {
    return pages[page_start + position / block_size] + (position % block_size) * channels;
}

__global__ void WritePagedKV(const float* k, const float* v, float* const* pages, const PagedQuery* queries,
                             std::size_t block_size, int channels, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto query = queries[i / channels];
    auto* dst = PageRow(pages, block_size, channels, query.page_start, query.position) + i % channels;
    dst[0] = k[i];
    dst[block_size * channels] = v[i];
}

// 每线程计算一个 query head；在线 softmax 不需要分配整张注意力矩阵。
__global__ void PagedCausalAttentionKernel(const float* q, float* const* pages, const PagedQuery* queries,
                                           std::size_t block_size, int channels, int heads,
                                           std::size_t rows, float* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto query = queries[i / heads];
    const int head_width = channels / heads;
    const auto head_offset = (i % heads) * head_width;
    const auto* q_row = q + i * head_width;
    auto* out = output + i * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    float maximum = -CUDART_INF_F;
    float denominator = 0.0f;
    for (int col = 0; col < head_width; ++col) out[col] = 0.0f;
    for (std::size_t pos = 0; pos <= query.position; ++pos) {
        const auto* key = PageRow(pages, block_size, channels, query.page_start, pos) + head_offset;
        const auto* value = key + block_size * channels;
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
    const auto* q_data = static_cast<const float*>(q.data_ptr());
    const auto* k_data = static_cast<const float*>(k.data_ptr());
    const auto* v_data = static_cast<const float*>(v.data_ptr());
    const auto* k_cache_data = static_cast<const float*>(k_cache.data_ptr());
    const auto* v_cache_data = static_cast<const float*>(v_cache.data_ptr());
    auto* prob_data = static_cast<float*>(prob.data_ptr());
    auto* result = static_cast<float*>(output.data_ptr());
    CausalAttentionKernel<<<Blocks(rows), kThreads>>>(
        q_data, k_data, v_data, k_cache_data, v_cache_data,
        k_cache.stride()[0], k_cache.stride()[1], v_cache.stride()[0], v_cache.stride()[1],
        q.size(0), q.size(1), heads, cached_token_len, prob_data, result);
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
    const auto* q_data = static_cast<const float*>(q.data_ptr());
    const auto* k_data = static_cast<const float*>(k.data_ptr());
    const auto* v_data = static_cast<const float*>(v.data_ptr());
    const auto* k_cache_data = static_cast<const float*>(k_cache.data_ptr());
    const auto* v_cache_data = static_cast<const float*>(v_cache.data_ptr());
    const auto* prob_data = static_cast<const float*>(prob.data_ptr());
    const auto* output_grad_data = static_cast<const float*>(output_grad.data_ptr());
    auto* dq_data = static_cast<float*>(dq.data_ptr());
    auto* dk_data = static_cast<float*>(dk.data_ptr());
    auto* dv_data = static_cast<float*>(dv.data_ptr());
    CausalAttentionGradKernel<<<Blocks(rows), kThreads>>>(
        q_data, k_data, v_data, k_cache_data, v_cache_data,
        q.size(0), q.size(1), heads, cached_token_len,
        prob_data, output_grad_data, dq_data, dk_data, dv_data);
    CUDA_CHECK(cudaGetLastError());
}

void PagedCausalAttentionCUDA(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                              Tensor& output) {
    const auto& batches = input.batches();
    const auto& cu_seqlens_q = input.cu_seqlens_q();
    std::vector<float*> pages;
    std::vector<PagedQuery> queries;
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const auto kv_len = batches[i].kv_len();
        const auto query_len = static_cast<std::size_t>(cu_seqlens_q[i + 1] - cu_seqlens_q[i]);
        const auto& block_addresses = batches[i].block_addresses();
        const auto page_start = pages.size();
        const auto needed_pages = (kv_len + query_len - 1) / block_size + 1;
        if (input.profile_block_size()) {
            pages.resize(page_start + needed_pages, nullptr);
        } else {
            for (std::size_t page = 0; page < needed_pages; ++page) {
                pages.push_back(block_addresses[page] + layer_offset);
            }
        }
        for (std::size_t row = 0; row < query_len; ++row) queries.push_back({page_start, kv_len + row});
    }

    // 只上传页地址和 query 位置。KV 本身留在块池里。
    const auto& allocator = GetAllocator(Device::kCUDA);
    const auto page_bytes = pages.size() * sizeof(float*);
    const auto query_bytes = queries.size() * sizeof(PagedQuery);
    const auto device_pages = allocator.allocate(page_bytes);
    const auto device_queries = allocator.allocate(query_bytes);
    CopyBytes(device_pages.get(), Device::kCUDA, pages.data(), Device::kCPU, page_bytes);
    CopyBytes(device_queries.get(), Device::kCUDA, queries.data(), Device::kCPU, query_bytes);
    const auto* page_table = static_cast<float* const*>(device_pages.get());
    const auto* query_table = static_cast<const PagedQuery*>(device_queries.get());

    if (input.profile_block_size()) {
        // 试跑保留真实页表、query 表和输出的显存占用，不解引用页表，也不写 KV。
        CUDA_CHECK(cudaMemsetAsync(output.data_ptr(), 0, output.nbytes(), nullptr));
        return;
    }

    WritePagedKV<<<Blocks(k.numel()), kThreads>>>(
        static_cast<const float*>(k.data_ptr()), static_cast<const float*>(v.data_ptr()),
        page_table, query_table, block_size, q.size(1), k.numel());
    CUDA_CHECK(cudaGetLastError());
    const auto rows = queries.size() * heads;
    PagedCausalAttentionKernel<<<Blocks(rows), kThreads>>>(
        static_cast<const float*>(q.data_ptr()), page_table, query_table, block_size, q.size(1), heads, rows,
        static_cast<float*>(output.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
