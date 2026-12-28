#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "backend/cuda/flash_attention.cuh"
#include "backend/common/dtype_dispatch.h"
#include "backend/dispatch.h"
#include "mini_infer/core/tensor/tensor.h"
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

template <typename CacheT>
__device__ CacheT* BlockRow(const PagedAttentionParams& params, int channels,
                            std::size_t block_start, std::size_t position) {
    auto* page = static_cast<CacheT*>(params.blocks[block_start + position / params.block_size]);
    return page + params.layer_offset + (position % params.block_size) * channels;
}

template <typename CacheT, typename T>
__global__ void WriteBlockKV(const T* k, const T* v, PagedAttentionParams params, int channels, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto row = i / channels;
    auto* dst = BlockRow<CacheT>(params, channels, params.block_starts[row], params.position_ids[row]) + i % channels;
    dst[0] = k[i];
    dst[params.block_size * channels] = v[i];
}

struct Partial64 {
    float acc[64];
    float maximum, sum;
};

// 每个中间结果保存一个头的未归一化分子、最大值和分母，工作区上限为 594 KiB。
constexpr int kMaxPartials = 2304;
constexpr int kSplitKVThreshold = 256;
constexpr int kMergeWarps = 8;

struct AttentionDevice {
    explicit AttentionDevice(int device) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    }

    // 同一线程的各层在默认流上顺序执行，复用试跑时计入峰值的工作区。
    Partial64* split_workspace() {
        if (!storage) storage.emplace(GetAllocator(Device::kCUDA).allocate(kMaxPartials * sizeof(Partial64)));
        return static_cast<Partial64*>(storage->get());
    }

    int sm_count;
    std::optional<DataPtr> storage;
};

AttentionDevice& CurrentAttentionDevice() {
    static thread_local std::map<int, AttentionDevice> devices;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    return devices.try_emplace(device, device).first->second;
}

enum class DecodePath { kWarp,
                        kBlock4,
                        kBlock16,
                        kSplitKV };

struct DecodeConfig {
    DecodePath path = DecodePath::kWarp;
    int splits = 1;
};

constexpr DecodeConfig SelectDecode64(std::size_t query_heads, int max_kv_len, std::size_t sm_count) {
    // 每个 SM 平均超过 9 个独立查询头时，优先让各头并行，不再拆分同一个头。
    if (max_kv_len < 16 || query_heads > 9 * sm_count) return {};
    // 仅当工作区能给每个头分配至少 4 段时才跨块归约，每段占用一个中间结果。
    constexpr int min_splits = 4;
    if (max_kv_len > kSplitKVThreshold && query_heads <= kMaxPartials / min_splits) {
        const int target_splits = std::min(128, max_kv_len / 8);
        const int workspace_limit = static_cast<int>(kMaxPartials / query_heads);
        return {DecodePath::kSplitKV, std::min(target_splits, workspace_limit)};
    }
    return {query_heads <= sm_count ? DecodePath::kBlock16 : DecodePath::kBlock4};
}

// 合并同一个头的多个分段。先统一 softmax 的最大值，再按列并行累加各段的分子和分母。
template <int Warps, typename T>
__device__ void Merge64(const Partial64* row, int splits, T* output) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    float peak = -CUDART_INF_F;
    for (int s = lane; s < splits; s += 32) peak = fmaxf(peak, row[s].maximum);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));

    float x = 0.0f, y = 0.0f, sum = 0.0f;
#pragma unroll 4
    for (int s = warp; s < splits; s += Warps) {
        const float weight = expf(row[s].maximum - peak);
        x += row[s].acc[lane] * weight;
        y += row[s].acc[lane + 32] * weight;
        sum += row[s].sum * weight;
    }
    if constexpr (Warps > 1) {
        __shared__ float acc[Warps][64], sums[Warps];
        acc[warp][lane] = x;
        acc[warp][lane + 32] = y;
        if (lane == 0) sums[warp] = sum;
        __syncthreads();
        if (warp != 0) return;
#pragma unroll
        for (int w = 1; w < Warps; ++w) {
            x += acc[w][lane];
            y += acc[w][lane + 32];
            sum += sums[w];
        }
    }
    output[lane] = static_cast<T>(x / sum);
    output[lane + 32] = static_cast<T>(y / sum);
}

template <typename T>
__global__ void MergeSplitKV64(const Partial64* partials, int splits, T* output) {
    Merge64<kMergeWarps>(partials + blockIdx.x * splits, splits, output + blockIdx.x * 64);
}

// 8 个 lane 合作读取 16 列。FP32 保留原有的求和顺序，半精度每个 lane 一次读取相邻两列。
template <typename CacheT>
__device__ float2 LoadPair64(const CacheT* src) {
    if constexpr (std::is_same_v<CacheT, float>) {
        return make_float2(src[0], src[8]);
    } else if constexpr (std::is_same_v<CacheT, __half>) {
        return __half22float2(*reinterpret_cast<const __half2*>(src));
    } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src));
    }
}

// 每个 warp 的四组线程交错遍历 KV，每轮处理 4 行。多个 warp 按轮次分摊同一个头。
template <typename CacheT, typename T>
__device__ __forceinline__ void AttentionWarp64(const T* q, const PagedAttentionParams& params, int kv_channels,
                                                int heads, std::size_t i, int split, int splits, T* output, Partial64* partial) {
    const auto block_start = params.block_starts[i / heads];
    const std::size_t position = params.position_ids[i / heads];
    const int group = threadIdx.x / 8, lane = threadIdx.x % 8;
    const int group_size = heads / (kv_channels / 64);
    // Q、分段结果和最终输出都沿用 LoadPair64 的列顺序。相邻半精度元素配对后，点积的求和顺序也会改变。
    const auto col = [lane](int j) {
        if constexpr (std::is_same_v<CacheT, float>) return lane + 8 * j;
        return 2 * lane + 16 * (j / 2) + j % 2;
    };
    const auto kv_offset = (i % heads / group_size) * 64 + col(0);
    const unsigned mask = 0xffu << (8 * group);
    float query[8], acc[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) query[j] = static_cast<float>(q[i * 64 + col(j)]);

    float maximum = -CUDART_INF_F, sum = 0.0f;
    // 展开相邻迭代，让后续 KV 的寻址和读取与当前行的点积重叠。
#pragma unroll 4
    for (std::size_t pos = 4 * split + group; pos <= position; pos += 4 * splits) {
        const auto* key = BlockRow<CacheT>(params, kv_channels, block_start, pos) + kv_offset;
        const auto* value = key + params.block_size * kv_channels;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 k = LoadPair64(key + 16 * j);
            dot += query[2 * j] * k.x;
            dot += query[2 * j + 1] * k.y;
        }
        for (int d = 4; d; d /= 2) dot += __shfl_xor_sync(mask, dot, d);
        const float score = dot * 0.125f;
        const float next = fmaxf(maximum, score);
        const float scale = expf(maximum - next), weight = expf(score - next);
        sum = sum * scale + weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = LoadPair64(value + 16 * j);
            acc[2 * j] = acc[2 * j] * scale + weight * v.x;
            acc[2 * j + 1] = acc[2 * j + 1] * scale + weight * v.y;
        }
        maximum = next;
    }

    // 各组先换到共同的最大值，再合并分子、分母。未读到 KV 的组贡献为零。
    float peak = maximum;
    for (int d = 16; d >= 8; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    // 变长批次中，整段都可能为空。避免 exp(-inf - -inf) 污染后续合并。
    const float scale = partial && peak == -CUDART_INF_F ? 0.0f : expf(maximum - peak);
    sum *= scale;
    for (int d = 16; d >= 8; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (partial && threadIdx.x == 0) {
        partial->maximum = peak;
        partial->sum = sum;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float value = acc[j] * scale;
        for (int d = 16; d >= 8; d /= 2) value += __shfl_xor_sync(0xffffffff, value, d);
        if (group == 0) {
            if (partial)
                partial->acc[col(j)] = value;
            else
                output[i * 64 + col(j)] = static_cast<T>(value / sum);
        }
    }
}

template <typename CacheT, typename T>
__global__ void PagedAttentionWarp64(const T* q, PagedAttentionParams params, int kv_channels,
                                     int heads, std::size_t count, T* output) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (i < count) AttentionWarp64<CacheT>(q, params, kv_channels, heads, i, 0, 1, output, nullptr);
}

// 短序列在同一个 block 内合并，省去第二次内核启动和全局内存读写。
template <int Warps, typename CacheT, typename T>
__global__ void PagedAttentionBlock64(const T* q, PagedAttentionParams params, int kv_channels, int heads, T* output) {
    __shared__ Partial64 partials[Warps];
    const std::size_t i = blockIdx.x;
    AttentionWarp64<CacheT>(q, params, kv_channels, heads, i, threadIdx.y, Warps, output, &partials[threadIdx.y]);
    __syncthreads();
    if (threadIdx.y == 0) Merge64<1>(partials, Warps, output + i * 64);
}

template <typename CacheT, typename T>
__global__ void SplitKV64(const T* q, PagedAttentionParams params, int kv_channels, int heads, Partial64* partials) {
    auto* partial = partials + blockIdx.x * gridDim.y + blockIdx.y;
    AttentionWarp64<CacheT, T>(q, params, kv_channels, heads, blockIdx.x, blockIdx.y, gridDim.y, nullptr, partial);
}

template <typename T>
bool CanFlashPrefill64(const T* q, const T* k, const T* v, const PagedAttentionParams& params, int count, int heads) {
    // Flash 只读当前 K/V；有历史的请求必须查页表。
    return !params.has_history && count >= 16 && heads <= 65535 && reinterpret_cast<std::uintptr_t>(q) % 32 == 0 &&
           reinterpret_cast<std::uintptr_t>(k) % 32 == 0 && reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
}

template <typename T>
void LaunchFlashPrefill64(const T* q, const T* k, const T* v, const PagedAttentionParams& params,
                          int count, int heads, int kv_channels, std::size_t sm_count, T* output) {
    // 无历史时，只有所有请求都达到最长长度，总 token 数才等于 batch_size × length。
    const int length = params.max_kv_len;
    const bool uniform = length % 16 == 0 && length / 16 <= 65535 && params.batch_size <= 65535 &&
                         static_cast<std::size_t>(params.batch_size) * length == static_cast<std::size_t>(count);
    const int channels = heads * 64;
    if (!uniform) {
        // 变长或请求边界未对齐：16 行 Q 可能来自多条请求，按各自的起点做掩码。
        FlashPrefill64<16, 4, true><<<dim3((count - 1) / 16 + 1, heads), dim3(32, 4)>>>(
            q, k, v, params.position_ids, channels, kv_channels, count, output);
    } else {
        // 合并相邻的 16 行 Q 来复用 K/V；整块读取要求长度可整除，合并后仍需每个 SM 有足够的块。
        dim3 grid(heads, params.batch_size, length / 16);
        const auto groups = static_cast<std::size_t>(heads) * params.batch_size;
        const auto blocks = groups * grid.z;
        if (length >= 128 && length % 64 == 0 && blocks / 4 >= 3 * sm_count) {
            grid.z /= 4;
            FlashPrefillWarp64<4><<<grid, dim3(32, 4)>>>(q, k, v, channels, kv_channels, length, output);
        } else if (length >= 128 && length % 32 == 0 && blocks / 2 >= 2 * sm_count) {
            grid.z /= 2;
            FlashPrefillWarp64<2><<<grid, dim3(32, 2)>>>(q, k, v, channels, kv_channels, length, output);
        } else if (length >= 256 && length % 64 == 0 && groups <= sm_count / 8 && blocks <= 4 * sm_count) {
            FlashPrefill64<64, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, params.position_ids, channels, kv_channels, length, output);
        } else if (length % 32 == 0 && groups <= sm_count / 4) {
            FlashPrefill64<32, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, params.position_ids, channels, kv_channels, length, output);
        } else if (length >= 96 && blocks >= 4 * sm_count) {
            FlashPrefill64<16, 2, false><<<grid, dim3(32, 2)>>>(q, k, v, params.position_ids, channels, kv_channels, length, output);
        } else {
            FlashPrefill64<16, 4, false><<<grid, dim3(32, 4)>>>(q, k, v, params.position_ids, channels, kv_channels, length, output);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// 其他头宽的通用路径。
template <typename CacheT, typename T>
__global__ void PagedCausalAttentionKernel(const T* q, PagedAttentionParams params, int channels,
                                           int kv_channels, int heads, std::size_t rows, float* output) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto block_start = params.block_starts[i / heads];
    const std::size_t position = params.position_ids[i / heads];
    const int head_width = channels / heads;
    const auto head_offset = ((i % heads) / (channels / kv_channels)) * head_width;
    const auto* q_row = q + i * head_width;
    auto* out = output + i * head_width;
    const float scale = rsqrtf(static_cast<float>(head_width));
    float maximum = -CUDART_INF_F;
    float denominator = 0.0f;
    for (int col = 0; col < head_width; ++col) out[col] = 0.0f;
    for (std::size_t pos = 0; pos <= position; ++pos) {
        const auto* key = BlockRow<CacheT>(params, kv_channels, block_start, pos) + head_offset;
        const auto* value = key + params.block_size * kv_channels;
        float dot = 0.0f;
        for (int col = 0; col < head_width; ++col) dot += static_cast<float>(q_row[col]) * static_cast<float>(key[col]);
        const float score = dot * scale;
        const float next_max = fmaxf(maximum, score);
        const float previous_scale = expf(maximum - next_max);
        const float weight = expf(score - next_max);
        denominator = denominator * previous_scale + weight;
        for (int col = 0; col < head_width; ++col) out[col] = out[col] * previous_scale + weight * static_cast<float>(value[col]);
        maximum = next_max;
    }
    for (int col = 0; col < head_width; ++col) out[col] /= denominator;
}

} // namespace

void PagedCausalAttentionCUDA(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                              const PagedAttentionParams& params, Tensor& output) {
    const auto rows = static_cast<std::size_t>(q.size(0)) * heads;
    auto* device = q.size(1) / heads == 64 ? &CurrentAttentionDevice() : nullptr;
    if (params.profile) {
        // 试跑使用整批 prefill，按后续长序列 decode 的需求预留。
        if (device && params.max_kv_len > kSplitKVThreshold) device->split_workspace();
        CUDA_CHECK(cudaMemsetAsync(output.data_ptr(), 0, output.nbytes(), nullptr));
        return;
    }

    // 只拆分每条请求恰有一个 query 的 decode。在写入 KV 前选定路径并申请工作区。
    const bool is_decode = q.size(0) == params.batch_size && params.has_history;
    const auto decode = device && is_decode ? SelectDecode64(rows, params.max_kv_len, device->sm_count) : DecodeConfig{};
    Partial64* partials = decode.path == DecodePath::kSplitKV ? device->split_workspace() : nullptr;

    DispatchAttentionDtypes(q.dtype(), params.kv_cache_dtype, [&](auto input_tag, auto cache_tag) {
        using T = CUDAFloat<typename decltype(input_tag)::type>;
        using CacheT = CUDAFloat<typename decltype(cache_tag)::type>;
        const auto* queries = static_cast<const T*>(q.data_ptr());
        const auto* keys = static_cast<const T*>(k.data_ptr());
        const auto* values = static_cast<const T*>(v.data_ptr());
        WriteBlockKV<CacheT><<<Blocks(k.numel()), kThreads>>>(keys, values, params, k.size(1), k.numel());
        CUDA_CHECK(cudaGetLastError());
        if (device) {
            const auto sm_count = static_cast<std::size_t>(device->sm_count);
            auto* out = static_cast<T*>(output.data_ptr());
            if constexpr (!std::is_same_v<T, float>) {
                if (CanFlashPrefill64(queries, keys, values, params, q.size(0), heads)) {
                    return LaunchFlashPrefill64(queries, keys, values, params, q.size(0), heads, k.size(1), sm_count, out);
                }
            }
            if (decode.path == DecodePath::kWarp) {
                const dim3 block(32, rows * 4 < sm_count ? 1 : 4);
                PagedAttentionWarp64<CacheT><<<(rows + block.y - 1) / block.y, block>>>(
                    queries, params, k.size(1), heads, rows, out);
            } else if (decode.path == DecodePath::kSplitKV) {
                SplitKV64<CacheT><<<dim3(rows, decode.splits), 32>>>(queries, params, k.size(1), heads, partials);
                CUDA_CHECK(cudaGetLastError());
                MergeSplitKV64<<<rows, dim3(32, kMergeWarps)>>>(partials, decode.splits, out);
            } else if (decode.path == DecodePath::kBlock16) {
                PagedAttentionBlock64<16, CacheT><<<rows, dim3(32, 16)>>>(queries, params, k.size(1), heads, out);
            } else {
                PagedAttentionBlock64<4, CacheT><<<rows, dim3(32, 4)>>>(queries, params, k.size(1), heads, out);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        PagedCausalAttentionKernel<CacheT><<<Blocks(rows), kThreads>>>(
            queries, params, q.size(1), k.size(1), heads, rows, static_cast<float*>(output.data_ptr()));
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace mtensor
