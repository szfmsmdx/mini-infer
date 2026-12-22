#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "backend/cuda/flash_attention.cuh"
#include "backend/common/dtype_dispatch.h"
#include "backend/dispatch.h"
#include "mini_infer/inference/model_input.h"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

constexpr unsigned int kThreads = 128;

unsigned int Blocks(std::size_t count) {
    return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
}

template <typename T>
using CUDAFloat = std::conditional_t<std::is_same_v<T, Float16>, __half,
                                     std::conditional_t<std::is_same_v<T, BFloat16>, __nv_bfloat16, float>>;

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

// D=64：一个 warp 算一个 query head。四组各 8 个线程交错遍历 KV，
// 每组同时读一行的 8 个相邻列，在线维护自己的 softmax 和加权输出。
template <typename T>
__global__ void PagedAttentionWarp64(const T* q, float* const* blocks, const BlockQuery* rows,
                                      std::size_t block_size, std::size_t layer_offset,
                                      int kv_channels, int heads, std::size_t count, T* output) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (i >= count) return;
    const auto row = rows[i / heads];
    const int group = threadIdx.x / 8, lane = threadIdx.x % 8;
    const int group_size = heads / (kv_channels / 64);
    const auto kv_offset = (i % heads / group_size) * 64 + lane;
    const unsigned mask = 0xffu << (8 * group);
    float query[8], acc[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) query[j] = static_cast<float>(q[i * 64 + lane + 8 * j]);

    float maximum = -CUDART_INF_F, sum = 0.0f;
    // 展开相邻迭代，让后续 KV 的寻址和读取与当前行的点积重叠。
#pragma unroll 4
    for (std::size_t pos = group; pos <= row.position; pos += 4) {
        const auto* key = BlockRow(blocks, block_size, kv_channels, layer_offset, row.block_start, pos) + kv_offset;
        const auto* value = key + block_size * kv_channels;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot += query[j] * key[8 * j];
        for (int d = 4; d; d /= 2) dot += __shfl_xor_sync(mask, dot, d);
        const float score = dot * 0.125f;
        const float next = fmaxf(maximum, score);
        const float scale = expf(maximum - next), weight = expf(score - next);
        sum = sum * scale + weight;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * scale + weight * value[8 * j];
        maximum = next;
    }

    // 各组先换到共同的最大值，再合并分子、分母。未读到 KV 的组贡献为零。
    float peak = maximum;
    for (int d = 16; d >= 8; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const float scale = expf(maximum - peak);
    sum *= scale;
    for (int d = 16; d >= 8; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float value = acc[j] * scale;
        for (int d = 16; d >= 8; d /= 2) value += __shfl_xor_sync(0xffffffff, value, d);
        if (group == 0) output[i * 64 + lane + 8 * j] = static_cast<T>(value / sum);
    }
}

// 只在整批都能直接读取当前 K/V 时走 Flash，否则由分页 warp 读取历史。
template <typename T>
bool LaunchFlashPrefill64(const T* q, const T* k, const T* v, const BlockQuery* rows, const ModelInput& input,
                         int heads, int kv_channels, T* output) {
    const int count = input.cu_seqlens_q().back();
    if (count < 16 || heads > 65535 || reinterpret_cast<std::uintptr_t>(q) % 32 != 0 ||
        reinterpret_cast<std::uintptr_t>(k) % 32 != 0 || reinterpret_cast<std::uintptr_t>(v) % 16 != 0) {
        return false;
    }

    const auto& batches = input.batches();
    const int length = batches.front().input_ids().size(0);
    bool uniform = length % 16 == 0 && length / 16 <= 65535 && batches.size() <= 65535;
    for (const auto& batch : batches) {
        if (batch.kv_len() != 0) return false;
        if (batch.input_ids().size(0) != length) uniform = false;
    }

    const int channels = heads * 64;
    if (!uniform) {
        // 变长或请求边界未对齐：16 行 Q 可能来自多条请求，按各自的起点做掩码。
        FlashPrefill64<16, 4, true><<<dim3((count - 1) / 16 + 1, heads), dim3(32, 4)>>>(
            q, k, v, rows, channels, kv_channels, count, output);
    } else {
        // 以 16 行 Q 的块数估算并行度。块数充足时，合并相邻 Q 块来复用同一份 K/V。
        // Q 和 K/V 都按整块读取，块大小必须整除每条请求的长度。
        dim3 grid(heads, batches.size(), length / 16);
        const auto groups = heads * batches.size();
        const auto blocks = groups * grid.z;
        if (length >= 128 && length % 64 == 0 && blocks >= 1536) {
            grid.z /= 4;
            FlashPrefillWarp64<4><<<grid, dim3(32, 4)>>>(q, k, v, channels, kv_channels, length, output);
        } else if (length >= 128 && length % 32 == 0 && blocks >= 512) {
            grid.z /= 2;
            FlashPrefillWarp64<2><<<grid, dim3(32, 2)>>>(q, k, v, channels, kv_channels, length, output);
        } else if (length >= 256 && length % 64 == 0 && groups <= 16 && blocks <= 512) {
            FlashPrefill64<64, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, rows, channels, kv_channels, length, output);
        } else if (length % 32 == 0 && groups <= 32) {
            FlashPrefill64<32, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, rows, channels, kv_channels, length, output);
        } else if (length >= 96 && blocks >= 512) {
            FlashPrefill64<16, 2, false><<<grid, dim3(32, 2)>>>(q, k, v, rows, channels, kv_channels, length, output);
        } else {
            FlashPrefill64<16, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, rows, channels, kv_channels, length, output);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// 其他头宽的通用路径。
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
        float dot = 0.0f;
        for (int col = 0; col < head_width; ++col) dot += static_cast<float>(q_row[col]) * key[col];
        const float score = dot * scale;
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

void PagedCausalAttentionCUDA(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const ModelInput& input, std::size_t block_size, std::size_t layer_offset,
                              Tensor& output) {
    const auto tables = input.cuda_block_tables();
    if (input.profile_block_size()) {
        CUDA_CHECK(cudaMemsetAsync(output.data_ptr(), 0, output.nbytes(), nullptr));
        return;
    }

    const auto* block_table = tables.first;
    const auto* block_query_table = tables.second;
    const auto rows = input.block_queries().size() * heads;
    DispatchFloatingDtypes(q.dtype(), [&](auto tag) {
        using T = CUDAFloat<typename decltype(tag)::type>;
        const auto* queries = static_cast<const T*>(q.data_ptr());
        const auto* keys = static_cast<const T*>(k.data_ptr());
        const auto* values = static_cast<const T*>(v.data_ptr());
        WriteBlockKV<<<Blocks(k.numel()), kThreads>>>(keys, values, block_table, block_query_table,
                                                      block_size, layer_offset, k.size(1), k.numel());
        CUDA_CHECK(cudaGetLastError());
        if (q.size(1) / heads == 64) {
            auto* out = static_cast<T*>(output.data_ptr());
            if constexpr (!std::is_same_v<T, float>) {
                if (LaunchFlashPrefill64(queries, keys, values, block_query_table, input, heads, k.size(1), out)) return;
            }
            const dim3 block(32, rows < 32 ? 1 : 4);
            PagedAttentionWarp64<<<(rows + block.y - 1) / block.y, block>>>(
                queries, block_table, block_query_table, block_size, layer_offset, k.size(1), heads, rows, out);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        PagedCausalAttentionKernel<<<Blocks(rows), kThreads>>>(
            queries, block_table, block_query_table, block_size, layer_offset, q.size(1), k.size(1),
            heads, rows, static_cast<float*>(output.data_ptr()));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace mtensor
