#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ops/norm/kernels.h"
#include "backend/common/dtype_dispatch.h"
#include "mini_infer/core/tensor/tensor.h"
#include "backend/cuda/cuda_index.cuh"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {

// RMSNorm 的最后一次乘法。前向用归一化结果乘权重，反向用修正后的输入梯度乘 inv_rms。
// 写回 FP16/BF16 时，若待转换的 FP32 操作数超出目标类型的正规数范围，就保留 FP32 做乘法。
// 半精度乘积过小或达到幅值上限时，也用原始操作数在 FP32 中重算。
template <typename T, typename Scale>
__device__ T ScaleNormalized(float value, Scale scale) {
    if constexpr (std::is_same_v<T, float>) {
        return value * scale;
    } else {
        constexpr float min_normal = std::is_same_v<T, __half> ? 0x1p-14f : 0x1p-126f;
        constexpr float max_finite = std::is_same_v<T, __half> ? 65504.0f : 0x1.fep127f;
        if constexpr (std::is_same_v<Scale, float>) {
            if (fabsf(scale) < min_normal || fabsf(scale) > max_finite) return static_cast<T>(value * scale);
        }
        const T result = __hmul(static_cast<T>(value), static_cast<T>(scale));
        // 半精度乘积可以精确扩展到 FP32，输入和乘积的范围检查共用一次回退。
        const float magnitude = fabsf(static_cast<float>(result));
        if (fabsf(value) < min_normal || fabsf(value) > max_finite || magnitude >= max_finite || magnitude < min_normal) {
            return static_cast<T>(value * static_cast<float>(scale));
        }
        return result;
    }
}

template <typename T>
__device__ float InverseRMS(float sum, float eps, const T* row, int features, std::size_t stride) {
    const float inv_rms = rsqrtf(sum / static_cast<float>(features) + eps);
    if (sum < 0x1p127f) return inv_rms;

    // 接近 FP32 上限时，分组与顺序累加可能只有一方溢出。与 CPU 一样，按原顺序重算这一行。
    float fallback = 0.0f;
    for (int i = 0; i < features; ++i) {
        const float value = static_cast<float>(row[i * stride]);
        fallback += value * value;
    }
    return rsqrtf(fallback / static_cast<float>(features) + eps);
}

// 连续行用一次向量访存读四个元素，平方和归约期间把输入和权重留在寄存器中。
template <typename T>
struct alignas(4 * sizeof(T)) NormPack {
    T data[4];
};

constexpr int kWarpSize = 32;
constexpr int kMaxPackedWarps = 8;

template <typename T>
__global__ void RMSNormPackedKernel(const NormPack<T>* x, const NormPack<T>* weight,
                                    NormPack<T>* output, int packs, float eps) {
    const int col = threadIdx.x;
    const auto row_start = static_cast<std::size_t>(blockIdx.x) * packs;
    const auto index = row_start + col;
    float values[4];
    NormPack<T> scale;
    float sum = 0.0f;
    if (col < packs) {
        const auto input = x[index];
        scale = weight[col];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = static_cast<float>(input.data[i]);
            sum += values[i] * values[i];
        }
    }

    // 每个 warp 写一份部分和。同步一次后，各 warp 独立算出相同的整行平方和。
    __shared__ float partial[kMaxPackedWarps];
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (col % kWarpSize == 0) partial[col / kWarpSize] = sum;
    __syncthreads();
    // 不足 8 个 warp 时补零，保持原有的蝶形归约顺序。
    const int slot = col % kMaxPackedWarps;
    sum = slot < blockDim.x / kWarpSize ? partial[slot] : 0.0f;
    for (int offset = kMaxPackedWarps / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);

    if (col < packs) {
        const auto* row = reinterpret_cast<const T*>(x + row_start);
        const float inv_rms = InverseRMS(sum, eps, row, packs * 4, 1);
        NormPack<T> result;
#pragma unroll
        for (int i = 0; i < 4; ++i) result.data[i] = ScaleNormalized<T>(values[i] * inv_rms, scale.data[i]);
        output[index] = result;
    }
}

constexpr int kNormThreads = 128;

// 一个 block 处理一行，沿特征维并行累加平方和，整行共用一个 FP32 归一化系数。
template <typename T>
__global__ void RMSNormKernel(const T* x, const T* weight, T* output,
#if __CUDA_ARCH__ >= 700
                              __grid_constant__
#endif
                              const CUDALayout x_layout,
                              std::size_t weight_stride, std::size_t rows, float eps) {
    using Reduction = cub::BlockReduce<float, kNormThreads>;
    __shared__ Reduction::TempStorage storage;
    __shared__ float inv_rms;
    const std::size_t features = x_layout.shape[x_layout.dim - 1];
    const auto stride = x_layout.stride[x_layout.dim - 1];

    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto* x_row = x + GetNumelIndex(row * features, x_layout);
        float sum_squares = 0.0f;
        for (std::size_t j = threadIdx.x; j < features; j += blockDim.x) {
            const float value = static_cast<float>(x_row[j * stride]);
            sum_squares += value * value;
        }
        const float total = Reduction(storage).Sum(sum_squares);
        if (threadIdx.x == 0) inv_rms = InverseRMS(total, eps, x_row, features, stride);
        __syncthreads();

        auto* output_row = output + row * features;
        for (std::size_t j = threadIdx.x; j < features; j += blockDim.x) {
            const float value = static_cast<float>(x_row[j * stride]);
            output_row[j] = ScaleNormalized<T>(value * inv_rms, weight[j * weight_stride]);
        }
        // 复用 block 前，等所有线程读完本行的 inv_rms。
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <typename T>
void LaunchRMSNorm(const Tensor& x, const Tensor& weight, float eps, Tensor& output) {
    const int features = weight.size(0);
    const std::size_t rows = x.numel() / features;
    const auto* input = static_cast<const T*>(x.data_ptr());
    const auto* scale = static_cast<const T*>(weight.data_ptr());
    auto* result = static_cast<T*>(output.data_ptr());
    using Pack = NormPack<T>;
    const auto aligned = [](const T* p) { return reinterpret_cast<std::uintptr_t>(p) % alignof(Pack) == 0; };
    const int packs = features / 4;
    if (features % 4 == 0 && packs <= kMaxPackedWarps * kWarpSize && rows <= 65535 &&
        x.is_contiguous() && weight.is_contiguous() && aligned(input) && aligned(scale) && aligned(result)) {
        const int threads = (packs + kWarpSize - 1) / kWarpSize * kWarpSize;
        RMSNormPackedKernel<<<static_cast<unsigned int>(rows), threads>>>(
            reinterpret_cast<const Pack*>(input), reinterpret_cast<const Pack*>(scale), reinterpret_cast<Pack*>(result), packs, eps);
    } else {
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(rows, 65535));
        RMSNormKernel<T><<<blocks, kNormThreads>>>(input, scale, result, PackLayout(x), weight.stride()[0], rows, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void RMSNormCUDA(const Tensor& x, const Tensor& weight, float eps, Tensor& output) {
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, float>) LaunchRMSNorm<float>(x, weight, eps, output);
        else if constexpr (std::is_same_v<T, Float16>) LaunchRMSNorm<__half>(x, weight, eps, output);
        else LaunchRMSNorm<__nv_bfloat16>(x, weight, eps, output);
    });
}

namespace {

// 每个线程处理一行。用 FP32 计算 grad * weight 及其投影差，避免两个大数相减前就发生半精度溢出。
// 保存每行的 inv_rms，供权重梯度复用。
template <typename T>
__global__ void RMSNormInputBackwardKernel(
    const T* x, const T* weight, const T* grad, T* dx, float* row_inv_rms,
    CUDALayout x_layout, CUDALayout grad_layout,
    std::size_t weight_stride, std::size_t rows, float eps
) {
    const std::size_t row =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const int features = x_layout.shape[x_layout.dim - 1];
    const auto* x_row = x + GetNumelIndex(row * features, x_layout);
    const auto* grad_row = grad + GetNumelIndex(row * features, grad_layout);
    auto* dx_row = dx + row * features;

    float sum_squares = 0.0f;
    float sum_grad_weight_x = 0.0f;
    for (int j = 0; j < features; ++j) {
        const float x_value = static_cast<float>(x_row[j * x_layout.stride[x_layout.dim - 1]]);
        const float grad_value = static_cast<float>(grad_row[j * grad_layout.stride[grad_layout.dim - 1]]);
        const float weight_value = static_cast<float>(weight[j * weight_stride]);
        sum_squares += x_value * x_value;
        sum_grad_weight_x += grad_value * weight_value * x_value;
    }
    const float mean_square = sum_squares / static_cast<float>(features);
    const float inv_rms = rsqrtf(mean_square + eps);
    row_inv_rms[row] = inv_rms;
    // 用归一化输入计算梯度，避免先算 RMS 倒数的三次方。
    const float mean_grad_weight_x_hat =
        (sum_grad_weight_x / static_cast<float>(features)) * inv_rms;

    for (int j = 0; j < features; ++j) {
        const float x_value = static_cast<float>(x_row[j * x_layout.stride[x_layout.dim - 1]]);
        const float grad_value = static_cast<float>(grad_row[j * grad_layout.stride[grad_layout.dim - 1]]);
        const float weight_value = static_cast<float>(weight[j * weight_stride]);
        const float x_hat = x_value * inv_rms;
        const float weighted_grad = grad_value * weight_value;
        const float corrected = weighted_grad - x_hat * mean_grad_weight_x_hat;
        dx_row[j] = ScaleNormalized<T>(corrected, inv_rms);
    }
}

// 每个线程负责一个特征，权重梯度跨所有行以 float 累加，最后写回。
template <typename T>
__global__ void RMSNormWeightBackwardKernel(
    const T* x, const T* grad, const float* row_inv_rms, T* dw,
    CUDALayout x_layout, CUDALayout grad_layout,
    std::size_t rows
) {
    const std::size_t j =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int features = x_layout.shape[x_layout.dim - 1];
    if (j >= features) return;

    float weight_grad = 0.0f;
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t index = row * features + j;
        const std::size_t x_offset = GetNumelIndex(index, x_layout);
        const std::size_t grad_offset = GetNumelIndex(index, grad_layout);
        const float x_value = static_cast<float>(x[x_offset]);
        const float grad_value = static_cast<float>(grad[grad_offset]);
        weight_grad += grad_value * x_value * row_inv_rms[row];
    }
    dw[j] = static_cast<T>(weight_grad);
}

template <typename T>
void LaunchRMSNormBackward(const Tensor& x, const Tensor& weight, const Tensor& output_grad,
                           float eps, Tensor& dx, Tensor& dw) {
    const int features = x.size(x.dim() - 1);
    const std::size_t rows = x.numel() / features;
    auto row_shape = x.shape().to_vector();
    row_shape.back() = 1;
    Tensor row_inv_rms(row_shape, Dtype::kFloat32, x.device());
    constexpr unsigned int threads = 256;
    const auto row_blocks = static_cast<unsigned int>((rows - 1) / threads + 1);
    const auto feature_blocks = static_cast<unsigned int>((features - 1) / threads + 1);

    const auto* input = static_cast<const T*>(x.data_ptr());
    const auto* scale = static_cast<const T*>(weight.data_ptr());
    const auto* grad = static_cast<const T*>(output_grad.data_ptr());
    auto* input_grad = static_cast<T*>(dx.data_ptr());
    auto* inv_rms = static_cast<float*>(row_inv_rms.data_ptr());
    RMSNormInputBackwardKernel<T><<<row_blocks, threads>>>(
        input, scale, grad, input_grad, inv_rms, PackLayout(x),
        PackLayout(output_grad), weight.stride()[0], rows, eps);
    CUDA_CHECK(cudaGetLastError());

    // 同一 stream 按序执行，第二个 kernel 读取第一个 kernel 写入的 inv_rms。
    auto* weight_grad = static_cast<T*>(dw.data_ptr());
    RMSNormWeightBackwardKernel<T><<<feature_blocks, threads>>>(
        input, grad, inv_rms, weight_grad, PackLayout(x),
        PackLayout(output_grad), rows);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void RMSNormBackwardCUDA(const Tensor& x, const Tensor& weight, const Tensor& output_grad,
                         float eps, Tensor& dx, Tensor& dw) {
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_same_v<T, float>)
            LaunchRMSNormBackward<float>(x, weight, output_grad, eps, dx, dw);
        else if constexpr (std::is_same_v<T, Float16>)
            LaunchRMSNormBackward<__half>(x, weight, output_grad, eps, dx, dw);
        else
            LaunchRMSNormBackward<__nv_bfloat16>(x, weight, output_grad, eps, dx, dw);
    });
}

}  // namespace mtensor
