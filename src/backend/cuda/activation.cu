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
#include "backend/cuda/cuda_mma.cuh"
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
                           __grid_constant__ // 整个 grid 共用只读布局，避免每个线程复制一份。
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

// 保留两次投影和 SiLU 各自的 BF16 舍入，不把中间张量写回显存。
__device__ __forceinline__ __nv_bfloat16 GateUpValue(float gate, float up) {
    return __hmul(SiluValue<__nv_bfloat16>(__float2bfloat16_rn(gate)), __float2bfloat16_rn(up));
}

// 单 token 沿用 GEMV 的归约顺序，一个 warp 复用输入，同时算同一列的 gate 和 up。
__global__ void GateUpGemv(const __nv_bfloat162* x, const __nv_bfloat162* gate,
                           const __nv_bfloat162* up, __nv_bfloat16* out, int pairs) {
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    float g = 0.0f, u = 0.0f;
#pragma unroll 4
    for (int p = threadIdx.x; p < pairs; p += 32) {
        const auto offset = static_cast<std::size_t>(col) * pairs + p;
        const float2 a = __bfloat1622float2(x[p]);
        const float2 b = __bfloat1622float2(gate[offset]);
        const float2 c = __bfloat1622float2(up[offset]);
        g += a.x * b.x;
        g += a.y * b.y;
        u += a.x * c.x;
        u += a.y * c.y;
    }
    for (int delta = 16; delta > 0; delta /= 2) {
        g += __shfl_down_sync(0xffffffff, g, delta);
        u += __shfl_down_sync(0xffffffff, u, delta);
    }
    if (threadIdx.x == 0) out[col] = GateUpValue(g, u);
}

// 每个 block 算 Rows × 16。沿 K 切成四份，与两次独立 BF16 投影保持相同的累加顺序。
template <int Rows, int Warps>
__global__ void GateUpProjection(const __nv_bfloat16* x, const __nv_bfloat16* gate,
                                 const __nv_bfloat16* up, __nv_bfloat16* out, int m, int k, int n) {
    const int row0 = blockIdx.y * Rows, col0 = blockIdx.x * 16;
    const int lane = threadIdx.x, warp = threadIdx.y;
#if __CUDA_ARCH__ >= 800
    constexpr int groups = Rows / 8;
    const int group = lane / 4, pair = lane % 4, stride = k / 8;
    const auto offset = static_cast<std::size_t>(col0 + group) * stride + pair;
    const auto* wg = reinterpret_cast<const uint4*>(gate) + offset;
    const auto* wu = reinterpret_cast<const uint4*>(up) + offset;
    const auto* inputs = reinterpret_cast<const uint4*>(x) + pair;
    // 小批量让四个 warp 并行切 K。大批量已有足够的行块，一个 warp 依次算四段，省去跨 warp 通信。
    static_assert(Warps == 1 || Warps == 4);
    constexpr int parts = 4 / Warps;
    __shared__ float2 partial[4][groups][4][32];
    float2 sums[groups][4] = {};
#pragma unroll 1
    for (int part = 0; part < parts; ++part) {
        float g[groups][4] = {}, u[groups][4] = {};
#pragma unroll 1
        for (int p = (warp + part) * 4; p < stride; p += 16) {
            const uint4 gl = wg[p], gh = wg[8 * stride + p];
            const uint4 ul = wu[p], uh = wu[8 * stride + p];
#pragma unroll
            for (int j = 0; j < groups; ++j) {
                const int row = min(row0 + j * 8 + group, m - 1);
                const uint4 a = inputs[row * stride + p];
                MmaBF16(g[j], gl, gh, a);
                MmaBF16(u[j], ul, uh, a);
            }
        }
#pragma unroll
        for (int j = 0; j < groups; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (Warps == 4) {
                    partial[warp][j][i][lane] = make_float2(g[j][i], u[j][i]);
                } else {
                    sums[j][i].x += g[j][i];
                    sums[j][i].y += u[j][i];
                }
            }
        }
    }
    if constexpr (Warps == 4) __syncthreads();
#pragma unroll
    for (int j = 0; j < groups; ++j) {
#pragma unroll
        for (int i = 0; i < parts; ++i) {
            // 四个输出位置由四个 warp 各写一个，或由同一 warp 全部写完。
            const int row = row0 + j * 8 + pair * 2 + (warp + i) % 2;
            const int col = col0 + group + (warp + i) / 2 * 8;
            if (row >= m) continue;
            float2 sum = sums[j][i];
            if constexpr (Warps == 4) {
                sum = partial[0][j][warp][lane];
#pragma unroll
                for (int t = 1; t < 4; ++t) {
                    const float2 v = partial[t][j][warp][lane];
                    sum.x += v.x;
                    sum.y += v.y;
                }
            }
            out[static_cast<std::size_t>(row) * n + col] = GateUpValue(sum.x, sum.y);
        }
    }
#else
    const int col = col0 + lane % 16;
    for (int row = row0 + warp * 2 + lane / 16; row < m && row < row0 + Rows; row += 2 * Warps) {
        float g = 0.0f, u = 0.0f;
        for (int p = 0; p < k; ++p) {
            const float a = static_cast<float>(x[static_cast<std::size_t>(row) * k + p]);
            const auto i = static_cast<std::size_t>(col) * k + p;
            g += a * static_cast<float>(gate[i]);
            u += a * static_cast<float>(up[i]);
        }
        out[static_cast<std::size_t>(row) * n + col] = GateUpValue(g, u);
    }
#endif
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
    case Dtype::kFloat32:
        LaunchSwiGLU<float>(gate, up, out);
        break;
    case Dtype::kFloat16:
        LaunchSwiGLU<__half>(gate, up, out);
        break;
    case Dtype::kBFloat16:
        LaunchSwiGLU<__nv_bfloat16>(gate, up, out);
        break;
    default:
        throw std::invalid_argument("swiglu: unsupported dtype");
    }
}

void GateUpSwiGLUCUDA(const Tensor& x, const Tensor& gate_weight, const Tensor& up_weight, Tensor& out) {
    const int m = x.size(0), k = x.size(1), n = gate_weight.size(0);
    const auto* a = static_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* gate = static_cast<const __nv_bfloat16*>(gate_weight.data_ptr());
    const auto* up = static_cast<const __nv_bfloat16*>(up_weight.data_ptr());
    auto* y = static_cast<__nv_bfloat16*>(out.data_ptr());
    const dim3 block(32, 4);
    if (m == 1) {
        GateUpGemv<<<n / 4, block>>>(reinterpret_cast<const __nv_bfloat162*>(a),
                                     reinterpret_cast<const __nv_bfloat162*>(gate),
                                     reinterpret_cast<const __nv_bfloat162*>(up), y, k / 2);
    } else if (m <= 8) {
        GateUpProjection<8, 4><<<n / 16, block>>>(a, gate, up, y, m, k, n);
    } else if (m <= 16) {
        GateUpProjection<16, 4><<<n / 16, block>>>(a, gate, up, y, m, k, n);
    } else if (m <= 128) {
        const dim3 grid(n / 16, (m + 31) / 32);
        GateUpProjection<32, 4><<<grid, block>>>(a, gate, up, y, m, k, n);
    } else {
        const dim3 grid(n / 16, (m + 47) / 48);
        GateUpProjection<48, 1><<<grid, 32>>>(a, gate, up, y, m, k, n);
    }
    CUDA_CHECK(cudaGetLastError());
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
