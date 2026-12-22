#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ops/activation/kernels.h"
#include "mini_infer/core/tensor/tensor.h"
#include "backend/cuda/cuda_index.cuh"
#include "backend/cuda/cuda_unary.cuh"
#include "core/runtime/cuda_check.h"
#include "mini_infer/ops/elementwise.h"

namespace mtensor {
namespace {

// 令 t = exp(-|x|)，使指数项始终不超过 1。正半轴计算 1 / (1 + t)，负半轴计算 t / (1 + t)。
template <typename In, typename Out>
__global__ void SigmoidKernel(const In* x, Out* out, std::size_t count, CUDALayout x_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    if constexpr (std::is_same_v<Out, float>) {
        const float v = static_cast<float>(x[xi]);
        const float t = expf(-fabsf(v));
        out[i] = v >= 0.0f ? 1.0f / (1.0f + t) : t / (1.0f + t);
    } else {
        const In v = x[xi];
        const In t = hexp(__hneg(__habs(v)));
        const bool negative = __hlt(v, In(0));
        const In q = __hdiv(negative ? t : In(1), __hadd(In(1), t));
        // 负半轴满足 s = t - t * s。用初值 q 代入右侧，FMA 只在算完 t - t * q 后舍入一次。
        out[i] = negative ? __hfma(__hneg(q), t, t) : q;
    }
}

template <typename In, typename Out>
void LaunchSigmoid(const Tensor& x, Tensor& out) {
    LaunchUnary<In, Out, SigmoidKernel<In, Out>>(x, out);
}

// 低于该阈值时 exp(-x) 可能溢出，改用 exp(x) 计算负半轴的等价式。
template <typename T>
constexpr float kSiluLower = std::is_same_v<T, __half> ? -11.0f : -80.0f;

template <typename Out, typename In>
__device__ Out SiluValue(In value) {
    if constexpr (!std::is_same_v<Out, float>) {
        // 直接做除法，避免先把 sigmoid(x) 舍入再乘 x。
        if (__hge(value, In(kSiluLower<In>))) {
            return __hdiv(value, __hadd(In(1), hexp(__hneg(value))));
        }
    }
    const float v = static_cast<float>(value);
    if (v < -80.0f) {
        // 负尾部用 double，避免 exp(x) 在乘 x 前下溢。
        const double t = ::exp(static_cast<double>(v));
        return static_cast<Out>(static_cast<float>(v * t / (1.0 + t)));
    }
    const float t = expf(-fabsf(v));
    return static_cast<Out>(v >= 0.0f ? v / (1.0f + t) : (v * t) / (1.0f + t));
}

template <typename In, typename Out>
__global__ void SiluKernel(const In* x, Out* out, std::size_t count,
#if __CUDA_ARCH__ >= 700
                           __grid_constant__    // 整个 grid 共用只读布局，避免每个线程复制一份。
#endif
                           const CUDALayout x_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = SiluValue<Out>(x[GetNumelIndex(i, x_layout)]);
}

// 任一元素落入负尾部时，分别按原精度计算。
template <typename T, typename Pair>
__device__ Pair SiluPairValue(Pair v) {
    const T lower(kSiluLower<T>);
    if (__hbge2(v, Pair(lower, lower))) {
        const Pair one(T(1), T(1));
        return __h2div(v, __hadd2(one, h2exp(__hneg2(v))));
    }
    return Pair(SiluValue<T>(v.x), SiluValue<T>(v.y));
}

template <typename T, typename Pair>
__global__ void SiluPackedKernel(const Pair* x, Pair* out, std::size_t pairs) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    out[i] = SiluPairValue<T>(x[i]);
}

template <typename In, typename Out>
void LaunchSilu(const Tensor& x, Tensor& out) {
    if constexpr (!std::is_same_v<Out, float>) {
        using Pair = std::conditional_t<std::is_same_v<In, __half>, __half2, __nv_bfloat162>;
        const auto count = x.numel();
        // 成对处理会减半线程数，小张量保留原有并行度。
        if (count >= 65536 && count % 2 == 0 && x.is_contiguous() &&
            reinterpret_cast<std::uintptr_t>(x.data_ptr()) % alignof(Pair) == 0 &&
            reinterpret_cast<std::uintptr_t>(out.data_ptr()) % alignof(Pair) == 0) {
            constexpr unsigned threads = 256;
            const auto pairs = count / 2;
            const auto blocks = static_cast<unsigned>((pairs - 1) / threads + 1);
            const auto* input = static_cast<const Pair*>(x.data_ptr());
            auto* output = static_cast<Pair*>(out.data_ptr());
            SiluPackedKernel<In><<<blocks, threads>>>(input, output, pairs);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    LaunchUnary<In, Out, SiluKernel<In, Out>>(x, out);
}

// 保留独立 SiLU 的舍入，只省去中间张量的写回和重读。
template <typename T, typename Value>
__global__ void SwiGLUKernel(const Value* gate, const Value* up, Value* out, std::size_t count) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (std::is_same_v<T, float>) {
        out[i] = SiluValue<float>(gate[i]) * up[i];
    } else if constexpr (std::is_same_v<T, Value>) {
        out[i] = __hmul(SiluValue<T>(gate[i]), up[i]);
    } else {
        out[i] = __hmul2(SiluPairValue<T>(gate[i]), up[i]);
    }
}

template <typename T>
void LaunchSwiGLU(const Tensor& gate, const Tensor& up, Tensor& out) {
    const auto count = gate.numel();
    if (count == 0) return;
    constexpr unsigned threads = 256;
    if constexpr (!std::is_same_v<T, float>) {
        using Pair = std::conditional_t<std::is_same_v<T, __half>, __half2, __nv_bfloat162>;
        if (count % 2 == 0 && reinterpret_cast<std::uintptr_t>(gate.data_ptr()) % alignof(Pair) == 0 &&
            reinterpret_cast<std::uintptr_t>(up.data_ptr()) % alignof(Pair) == 0 &&
            reinterpret_cast<std::uintptr_t>(out.data_ptr()) % alignof(Pair) == 0) {
            const auto pairs = count / 2;
            const auto blocks = static_cast<unsigned>((pairs - 1) / threads + 1);
            SwiGLUKernel<T><<<blocks, threads>>>(static_cast<const Pair*>(gate.data_ptr()),
                                                  static_cast<const Pair*>(up.data_ptr()),
                                                  static_cast<Pair*>(out.data_ptr()), pairs);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const auto blocks = static_cast<unsigned>((count - 1) / threads + 1);
    SwiGLUKernel<T><<<blocks, threads>>>(static_cast<const T*>(gate.data_ptr()),
                                          static_cast<const T*>(up.data_ptr()),
                                          static_cast<T*>(out.data_ptr()), count);
    CUDA_CHECK(cudaGetLastError());
}

// Sigmoid 和 SiLU 反向共用的缩放步骤。用 FP32 导数乘上游梯度，数值范围允许时用半精度乘法。
template <typename T>
__device__ T ScaleGradient(T grad, float derivative) {
    // 极小导数先舍入可能归零，而与大上游梯度相乘后仍可表示。
    constexpr float min_normal = std::is_same_v<T, __half> ? 0x1p-14f : FLT_MIN;
    constexpr float largest = std::is_same_v<T, __half> ? 65504.0f : 0x1.fep127f;
    if (fabsf(derivative) < min_normal)
        return static_cast<T>(static_cast<float>(grad) * derivative);
    const T result = __hmul(grad, static_cast<T>(derivative));
    // 接近上限时，提前舍入导数可能改变最终结果是否溢出。
    if (__hge(__habs(result), T(largest)))
        return static_cast<T>(static_cast<float>(grad) * derivative);
    return result;
}

// 从输入重算导数 t / (1 + t)²，避免半精度前向结果已舍入到 0 或 1 时丢失梯度。
template <typename T>
__global__ void SigmoidBackwardKernel(const T* x, const T* grad, T* dx,
                                      std::size_t count, CUDALayout x_layout, CUDALayout grad_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    const auto gi = GetNumelIndex(i, grad_layout);
    const float value = static_cast<float>(x[xi]);
    const float t = expf(-fabsf(value));
    const float denominator = 1.0f + t;
    if constexpr (std::is_same_v<T, float>) {
        dx[i] = (grad[gi] * t) / (denominator * denominator);
    } else {
        dx[i] = ScaleGradient(grad[gi], t / (denominator * denominator));
    }
}

template <typename T>
void LaunchSigmoidBackward(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    LaunchBackward<T, SigmoidBackwardKernel<T>>(x, output_grad, dx);
}

// 半精度输入通常用 FP32 计算 SiLU 导数。FP32 输入或 x < -80 时，用 double 算完导数并乘上游梯度。
template <typename T>
__global__ void SiluBackwardKernel(const T* x, const T* grad, T* dx,
                                      std::size_t count, CUDALayout x_layout, CUDALayout grad_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    const auto gi = GetNumelIndex(i, grad_layout);
    const float value = static_cast<float>(x[xi]);
    if constexpr (!std::is_same_v<T, float>) {
        if (value >= -80.0f) {
            // 导数过零处的相消保留 FP32。
            const float t = expf(-fabsf(value));
            const float denom = (1.0f + t) * (1.0f + t);
            const float derivative = value >= 0.0f ? (1.0f + t + value * t) / denom
                                                   : t * ((1.0f + value) + t) / denom;
            dx[i] = ScaleGradient(grad[gi], derivative);
            return;
        }
    }
    // 负尾部的指数在 FP32 中也可能下溢，乘大梯度后却仍然可表示。
    const double v = value;
    const double t = ::exp(-::fabs(v));
    const double denom = (1.0 + t) * (1.0 + t);
    const double derivative = v >= 0.0 ? (1.0 + t + v * t) / denom
                                       : t * ((1.0 + v) + t) / denom;
    const float upstream = static_cast<float>(grad[gi]);
    dx[i] = static_cast<T>(static_cast<float>(upstream * derivative));
}

template <typename T>
void LaunchSiluBackward(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    LaunchBackward<T, SiluBackwardKernel<T>>(x, output_grad, dx);
}

}  // namespace

void SigmoidCUDA(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchSigmoid<float, float>(x, out); break;
        case Dtype::kFloat16: LaunchSigmoid<__half, __half>(x, out); break;
        case Dtype::kBFloat16: LaunchSigmoid<__nv_bfloat16, __nv_bfloat16>(x, out); break;
        case Dtype::kInt8: LaunchSigmoid<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: LaunchSigmoid<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: LaunchSigmoid<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: LaunchSigmoid<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: LaunchSigmoid<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("sigmoid: unsupported dtype");
    }
}

void SiluCUDA(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchSilu<float, float>(x, out); break;
        case Dtype::kFloat16: LaunchSilu<__half, __half>(x, out); break;
        case Dtype::kBFloat16: LaunchSilu<__nv_bfloat16, __nv_bfloat16>(x, out); break;
        case Dtype::kInt8: LaunchSilu<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: LaunchSilu<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: LaunchSilu<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: LaunchSilu<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: LaunchSilu<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("silu: unsupported dtype");
    }
}

void SwiGLUCUDA(const Tensor& gate, const Tensor& up, Tensor& out) {
    switch (gate.dtype()) {
        case Dtype::kFloat32: LaunchSwiGLU<float>(gate, up, out); break;
        case Dtype::kFloat16: LaunchSwiGLU<__half>(gate, up, out); break;
        case Dtype::kBFloat16: LaunchSwiGLU<__nv_bfloat16>(gate, up, out); break;
        default: throw std::invalid_argument("swiglu: unsupported dtype");
    }
}

void SigmoidBackwardCUDA(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchSigmoidBackward<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: LaunchSigmoidBackward<__half>(x, output_grad, dx); break;
        case Dtype::kBFloat16: LaunchSigmoidBackward<__nv_bfloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("sigmoid backward: unsupported dtype");
    }
}

void SiluBackwardCUDA(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchSiluBackward<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: LaunchSiluBackward<__half>(x, output_grad, dx); break;
        case Dtype::kBFloat16: LaunchSiluBackward<__nv_bfloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("silu backward: unsupported dtype");
    }
}

void SoftmaxCUDA(const Tensor& x, int dim, Tensor& prob) {
    const Tensor weights = (x - x.max(dim, /*keepdim=*/true)).exp();
    const Tensor sum = weights.sum(dim, /*keepdim=*/true);
    div_out(weights, sum.broadcast(x.shape()), prob);
}

void SoftmaxBackwardCUDA(const Tensor& prob, const Tensor& output_grad, int dim, Tensor& dx) {
    const Tensor weighted = prob * output_grad;
    sub_out(weighted, prob * weighted.sum(dim, /*keepdim=*/true), dx);
}

}  // namespace mtensor
