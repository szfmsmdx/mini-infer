#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ops/reduction/kernels.h"
#include "mini_infer/core/tensor/tensor.h"
#include "backend/cuda/cuda_index.cuh"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

constexpr int kThreads = 1024;
constexpr int kWarpSize = 32;

// 每个 warp 先归约自己的值，再由第一个 warp 归约 32 个部分和。
template <typename T>
__device__ T BlockReduceSum(T value, T* shared) {
    int tid = threadIdx.x;
    int warp = tid / kWarpSize;
    int lane = tid % kWarpSize;
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        value = shared[lane];
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
    }
    return value;
}

__device__ float ReadFloat(const void* input, Dtype dtype, std::size_t offset) {
    switch (dtype) {
        case Dtype::kFloat32: return static_cast<const float*>(input)[offset];
        case Dtype::kFloat16: return __half2float(static_cast<const __half*>(input)[offset]);
        case Dtype::kBFloat16: return __bfloat162float(static_cast<const __nv_bfloat16*>(input)[offset]);
        default: return 0.0f;
    }
}

__device__ unsigned long long ReadInteger(const void* input, Dtype dtype, std::size_t offset) {
    switch (dtype) {
        case Dtype::kInt8: return static_cast<unsigned long long>(static_cast<const std::int8_t*>(input)[offset]);
        case Dtype::kUInt8: return static_cast<const std::uint8_t*>(input)[offset];
        case Dtype::kInt16: return static_cast<unsigned long long>(static_cast<const std::int16_t*>(input)[offset]);
        case Dtype::kInt32: return static_cast<unsigned long long>(static_cast<const std::int32_t*>(input)[offset]);
        case Dtype::kInt64: return static_cast<unsigned long long>(static_cast<const std::int64_t*>(input)[offset]);
        default: return 0;
    }
}

__device__ void WriteFloat(void* output, Dtype dtype, std::size_t i, float value) {
    if (dtype == Dtype::kFloat32)
        static_cast<float*>(output)[i] = value;
    else if (dtype == Dtype::kFloat16)
        static_cast<__half*>(output)[i] = __float2half_rn(value);
    else
        static_cast<__nv_bfloat16*>(output)[i] = __float2bfloat16_rn(value);
}

__device__ std::size_t GroupStart(std::size_t group, std::size_t count, std::size_t inner_size) {
    return group / inner_size * count * inner_size + group % inner_size;
}

// 每个线程归约两个 FP16 或 BF16 元素，直接用半精度加法求和。
// 求均值时，若 a + b 溢出，就改算 a / 2 + b / 2，避免本可表示的均值变成无穷。
template <typename T>
__global__ void ReducePairKernel(const T* input, T* output, CUDALayout layout,
                                 std::size_t groups, std::size_t inner, bool mean) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    const std::size_t start = GroupStart(i, 2, inner);
    const T a = input[GetNumelIndex(start, layout)];
    const T b = input[GetNumelIndex(start + inner, layout)];
    T result = __hadd(a, b);
    // 与从 +0 开始的归约一致，两个 -0 相加也返回 +0。
    if (__heq(result, T(0.0f))) result = T(0.0f);
    if (mean) {
        const T half_scale(0.5f);
        result = __hisinf(result) ? __hadd(__hmul(a, half_scale), __hmul(b, half_scale))
                                  : __hmul(result, half_scale);
    }
    output[i] = result;
}

// 全量归约只启动一个 block。各 warp 分段累加，线程 0 在块内归约后写回唯一的结果。
template <typename T>
__global__ void SumKernel(const void* input, void* output, Dtype dtype,
                          CUDALayout layout, std::size_t numel, bool mean) {
    __shared__ T shared[kWarpSize];
    int idx = threadIdx.x;
    int warp = idx / kWarpSize;
    int lane = idx % kWarpSize;
    const std::size_t warp_elements = ((numel - 1) / kThreads + 1) * kWarpSize;
    const std::size_t warp_start = warp * warp_elements;
    const std::size_t warp_end = warp_start + warp_elements;

    // 单个线程 sum
    T value = 0;
    for (std::size_t i = warp_start + lane; i < warp_end && i < numel; i += kWarpSize) {
        const std::size_t offset = GetNumelIndex(i, layout);
        if constexpr (std::is_same_v<T, float>) {
            value += ReadFloat(input, dtype, offset);
        } else {
            value += ReadInteger(input, dtype, offset);
        }
    }

    // 把各线程的局部和归约成块内总和。
    T total = BlockReduceSum(value, shared);
    if (idx == 0) {
        if constexpr (std::is_same_v<T, float>) {
            if (mean) total /= static_cast<float>(numel);
            WriteFloat(output, dtype, 0, total);
        } else {
            // 按位保存 64 位回绕结果，与 CPU 整数归约一致。
            memcpy(output, &total, sizeof(total));
        }
    }
}

// 指定维度时，每个线程计算一个输出元素。先定位组首，再沿 stride[dim] 读取整组。
template <typename T>
__global__ void SumKernel(const void* input, void* output, Dtype dtype,
                          CUDALayout layout, std::size_t output_numel, int dim, bool mean) {
    const std::size_t out = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (out >= output_numel) return;
    std::size_t index = out;
    std::size_t base = 0;
    for (int axis = layout.dim - 1; axis >= 0; --axis) {
        if (axis == dim) continue;
        base += (index % layout.shape[axis]) * layout.stride[axis];
        index /= layout.shape[axis];
    }

    // 单线程 sum
    T value = 0;
    for (int j = 0; j < layout.shape[dim]; ++j) {
        const std::size_t offset = base + j * layout.stride[dim];
        if constexpr (std::is_same_v<T, float>) value += ReadFloat(input, dtype, offset);
        else value += ReadInteger(input, dtype, offset);
    }
    
    if constexpr (std::is_same_v<T, float>) {
        if (mean) value /= static_cast<float>(layout.shape[dim]);
        WriteFloat(output, dtype, out, value);
    } else {
        memcpy(static_cast<std::byte*>(output) + out * sizeof(value), &value, sizeof(value));
    }
}

// 浮点 sum 和 mean 共用此入口。groups 是输出元素数，count 是每组要归约的输入元素数。
// 每组恰好两个半精度元素时调用 ReducePairKernel，其余情况用 SumKernel 在 FP32 中累加。
// mean 在同一个 kernel 内完成缩放，避免把中间和写回半精度 Tensor 后再求均值。
void ReduceFloating(const void* input, void* output, Dtype dtype, CUDALayout layout,
                    std::size_t groups, std::size_t count, int dim, bool mean) {
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned>((groups - 1) / threads + 1);
    if (count == 2 && dtype != Dtype::kFloat32) {
        // inner 是同组两个元素的逻辑下标之差，实际存储偏移由 GetNumelIndex 根据视图布局计算。
        std::size_t inner = 1;
        if (dim >= 0) {
            for (int i = dim + 1; i < layout.dim; ++i) inner *= layout.shape[i];
        }
        if (dtype == Dtype::kFloat16) {
            ReducePairKernel<<<blocks, threads>>>(static_cast<const __half*>(input),
                                                  static_cast<__half*>(output), layout, groups, inner, mean);
        } else {
            ReducePairKernel<<<blocks, threads>>>(static_cast<const __nv_bfloat16*>(input),
                                                  static_cast<__nv_bfloat16*>(output), layout, groups, inner, mean);
        }
    } else if (dim == -1) {
        SumKernel<float><<<1, kThreads>>>(input, output, dtype, layout, count, mean);
    } else {
        SumKernel<float><<<blocks, threads>>>(input, output, dtype, layout, groups, dim, mean);
    }
}

// 每组只计算一次 grad / count。若半精度能精确表示 FP32 倒数，就乘以倒数，否则直接做 FP32 除法。
template <typename T>
__global__ void MeanGradKernel(const T* grad, T* scaled_grad, CUDALayout layout, std::size_t numel, float count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    const T g = grad[GetNumelIndex(i, layout)];
    if constexpr (!std::is_same_v<T, float>) {
        const T scale(1.0f / count);
        if (static_cast<float>(scale) == 1.0f / count) {
            scaled_grad[i] = __hmul(g, scale);
            return;
        }
    }
    scaled_grad[i] = static_cast<T>(static_cast<float>(g) / count);
}

constexpr int kExtremaThreads = 256;

template <typename T>
__device__ T ReadExtrema(const void* input, Dtype dtype, std::size_t offset) {
    if constexpr (std::is_same_v<T, float>) {
        return ReadFloat(input, dtype, offset);
    } else {
        switch (dtype) {
            case Dtype::kInt8: return static_cast<const std::int8_t*>(input)[offset];
            case Dtype::kUInt8: return static_cast<const std::uint8_t*>(input)[offset];
            case Dtype::kInt16: return static_cast<const std::int16_t*>(input)[offset];
            case Dtype::kInt32: return static_cast<const std::int32_t*>(input)[offset];
            case Dtype::kInt64: return static_cast<const std::int64_t*>(input)[offset];
            default: return 0;
        }
    }
}

template <typename T>
__device__ bool PreferExtrema(T value, std::size_t index, T best, std::size_t best_index, bool maximum) {
    if constexpr (std::is_same_v<T, float>) {
        const bool nan = isnan(value);
        const bool best_nan = isnan(best);
        if (nan != best_nan) return nan;
        if (nan) return index < best_index;
    }
    if (value == best) return index < best_index;
    return maximum ? value > best : value < best;
}

// 一个 block 合作归约一组，等值时保留最早元素的原始编码。
template <typename T>
__global__ void ExtremaKernel(const void* input, void* output, Dtype dtype,
                              CUDALayout layout,
                              std::size_t groups, std::size_t count, std::size_t inner_size,
                              std::size_t element_size, bool maximum) {
    __shared__ T best_values[kExtremaThreads];
    __shared__ std::size_t best_indices[kExtremaThreads];
    const unsigned int tid = threadIdx.x;
    for (std::size_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const std::size_t start = GroupStart(group, count, inner_size);
        std::size_t best = count;
        T best_value{};
        for (std::size_t j = tid; j < count; j += kExtremaThreads) {
            const std::size_t i = start + j * inner_size;
            const std::size_t offset = GetNumelIndex(i, layout);
            const T value = ReadExtrema<T>(input, dtype, offset);
            if (best == count || PreferExtrema(value, j, best_value, best, maximum)) {
                best = j;
                best_value = value;
            }
        }
        best_values[tid] = best_value;
        best_indices[tid] = best;
        __syncthreads();
        for (unsigned int step = kExtremaThreads / 2; step > 0; step /= 2) {
            if (tid < step) {
                const auto other = best_indices[tid + step];
                const auto value = best_values[tid + step];
                if (other != count && (best_indices[tid] == count ||
                    PreferExtrema(value, other, best_values[tid], best_indices[tid], maximum))) {
                    best_indices[tid] = other;
                    best_values[tid] = value;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const std::size_t i = start + best_indices[0] * inner_size;
            const std::size_t offset = GetNumelIndex(i, layout);
            const auto* bytes = static_cast<const std::byte*>(input);
            auto* result = static_cast<std::byte*>(output);
            memcpy(result + group * element_size, bytes + offset * element_size, element_size);
        }
        __syncthreads();
    }
}

__device__ bool MatchesExtrema(const void* input, Dtype dtype, std::size_t i, float best,
                                const CUDALayout& layout) {
    const float value = ReadFloat(input, dtype, GetNumelIndex(i, layout));
    return value == best || (isnan(value) && isnan(best));
}

__global__ void ExtremaGradKernel(const void* input, const void* extrema, const void* grad, void* input_grad,
                                  Dtype dtype, CUDALayout layout, std::size_t groups, std::size_t count,
                                  std::size_t inner_size) {
    __shared__ std::size_t tie_counts[kExtremaThreads];
    const unsigned int tid = threadIdx.x;
    for (std::size_t group = blockIdx.x; group < groups; group += gridDim.x) {
        const std::size_t start = GroupStart(group, count, inner_size);
        const float best = ReadFloat(extrema, dtype, group);
        std::size_t ties = 0;
        for (std::size_t j = tid; j < count; j += kExtremaThreads) {
            ties += MatchesExtrema(input, dtype, start + j * inner_size, best, layout);
        }
        tie_counts[tid] = ties;
        __syncthreads();
        for (unsigned int step = kExtremaThreads / 2; step > 0; step /= 2) {
            if (tid < step) tie_counts[tid] += tie_counts[tid + step];
            __syncthreads();
        }
        const float share = ReadFloat(grad, dtype, group) / static_cast<float>(tie_counts[0]);
        for (std::size_t j = tid; j < count; j += kExtremaThreads) {
            const std::size_t i = start + j * inner_size;
            const bool matches = MatchesExtrema(input, dtype, i, best, layout);
            WriteFloat(input_grad, dtype, i, matches ? share : 0.0f);
        }
        __syncthreads();
    }
}

}  // namespace

void SumCUDA(const void* input, void* output, Dtype dtype, CUDALayout layout, std::size_t numel) {
    const bool floating = dtype == Dtype::kFloat32 || dtype == Dtype::kFloat16 ||
                          dtype == Dtype::kBFloat16;
    if (floating) {
        ReduceFloating(input, output, dtype, layout, 1, numel, -1, false);
    } else {
        SumKernel<unsigned long long><<<1, kThreads>>>(input, output, dtype, layout, numel, false);
    }
    CUDA_CHECK(cudaGetLastError());
}

void SumCUDA(const void* input, void* output, Dtype dtype, CUDALayout layout, std::size_t output_numel, int dim) {
    constexpr int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((output_numel + threads - 1) / threads);
    const bool floating = dtype == Dtype::kFloat32 || dtype == Dtype::kFloat16 ||
                          dtype == Dtype::kBFloat16;
    if (floating) {
        ReduceFloating(input, output, dtype, layout, output_numel, layout.shape[dim], dim, false);
    } else {
        SumKernel<unsigned long long><<<blocks, threads>>>(
            input, output, dtype, layout, output_numel, dim, false);
    }
    CUDA_CHECK(cudaGetLastError());
}

void MeanCUDA(const Tensor& input, int dim, bool /*keepdim*/, Tensor& out) {
    const std::size_t count = dim == -1 ? input.numel() : input.size(dim);
    ReduceFloating(input.data_ptr(), out.data_ptr(), input.dtype(), PackLayout(input), out.numel(), count, dim, true);
    CUDA_CHECK(cudaGetLastError());
}

// 先按上游梯度的形状保存各组的梯度，再补回被移除的归约维，用广播视图将梯度分给组内所有元素。
void MeanBackwardCUDA(const Tensor& input, const Tensor& output_grad, int dim, Tensor& dx) {
    const float count = static_cast<float>(dim == -1 ? input.numel() : input.size(dim));
    Tensor scaled_grad(output_grad.shape(), input.dtype(), input.device());
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned>((output_grad.numel() - 1) / threads + 1);
    const auto launch = [&](auto tag) {
        using T = decltype(tag);
        MeanGradKernel<<<blocks, threads>>>(static_cast<const T*>(output_grad.data_ptr()),
                                            static_cast<T*>(scaled_grad.data_ptr()), PackLayout(output_grad), output_grad.numel(), count);
    };
    if (input.dtype() == Dtype::kFloat16)
        launch(__half{});
    else if (input.dtype() == Dtype::kBFloat16)
        launch(__nv_bfloat16{});
    else
        launch(float{});
    CUDA_CHECK(cudaGetLastError());
    if (dim >= 0 && scaled_grad.dim() != input.dim()) {
        scaled_grad = scaled_grad.unsqueeze(dim);
    }
    dx = scaled_grad.broadcast(input.shape());
}

void ExtremaCUDA(const Tensor& input, Tensor& output, std::size_t inner_size, bool maximum) {
    const Dtype dtype = input.dtype();
    const std::size_t groups = output.numel();
    const std::size_t count = input.numel() / groups;
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(groups, 65535));
    if (dtype == Dtype::kFloat32 || dtype == Dtype::kFloat16 || dtype == Dtype::kBFloat16) {
        ExtremaKernel<float><<<blocks, kExtremaThreads>>>(
            input.data_ptr(), output.data_ptr(), dtype, PackLayout(input),
            groups, count, inner_size, input.element_size(), maximum);
    } else {
        ExtremaKernel<std::int64_t><<<blocks, kExtremaThreads>>>(
            input.data_ptr(), output.data_ptr(), dtype, PackLayout(input),
            groups, count, inner_size, input.element_size(), maximum);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ExtremaGradCUDA(const Tensor& input, const Tensor& extrema, const Tensor& grad,
                     Tensor& input_grad, std::size_t inner_size) {
    const std::size_t groups = extrema.numel();
    const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(groups, 65535));
    ExtremaGradKernel<<<blocks, kExtremaThreads>>>(
        input.data_ptr(), extrema.data_ptr(), grad.data_ptr(), input_grad.data_ptr(), input.dtype(),
        PackLayout(input), groups,
        input.numel() / groups, inner_size);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace mtensor
