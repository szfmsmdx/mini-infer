#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "ops/elementwise/kernels.h"
#include "mini_infer/ops/elementwise.h"
#include "backend/cuda/cuda_index.cuh"
#include "backend/cuda/cuda_unary.cuh"
#include "core/runtime/cuda_check.h"

namespace mtensor {
namespace {
enum class Op { Add, Sub, Mul, Div, Neg };

// FP16/BF16 除法先用倒数 r 估算商 q = a * r，再用余数 a - q * b 校正一次。
// 两次 FMA 分别计算余数和校正后的商，避免先把 q * b 舍入到半精度再做减法。
template <typename T>
__device__ T DivideHalf(T a, T b) {
    const T r = hrcp(b);
    const T q = __hmul(a, r);
    constexpr float min_normal = std::is_same_v<T, __half> ? 0x1p-14f : FLT_MIN;
    constexpr float largest = std::is_same_v<T, __half> ? 65504.0f : 0x1.fep127f;
    // 被除数或倒数过小、估商为零或达到幅值上限时，余数校正可能失效，改用原始输入做 FP32 除法。
    if (__hlt(__habs(a), T(4 * min_normal)) || __hlt(__habs(r), T(min_normal)) ||
        __heq(q, T(0)) || __hge(__habs(q), T(largest))) {
        return static_cast<T>(static_cast<float>(a) / static_cast<float>(b));
    }
    const T residual = __hfma(__hneg(q), b, a);
    return __hfma(residual, r, q);
}

// 每次计算一个元素。FP16 和 BF16 的加减乘分别调用 __half 和 __nv_bfloat16 对应的 CUDA 重载。
// 具体指令取决于目标架构，例如 SM80 可用 BF16 的融合乘加计算 a * 1 + b。
template <typename T, Op op>
__device__ T Calculate(T a, T b) {
    if constexpr (std::is_integral_v<T>) {  // int 回环机制
        using U = std::make_unsigned_t<T>;
        if constexpr (op == Op::Div) {
            if (b == 0) return 0;
            if constexpr (std::is_signed_v<T>) {
                const U min_bits = U{1} << (sizeof(T) * 8 - 1);
                if (static_cast<U>(a) == min_bits && b == T(-1)) return a;
            }
            return static_cast<T>(a / b);
        } else {
            const U ua = static_cast<U>(a);
            U bits;
            if constexpr (op == Op::Neg) {
                bits = static_cast<U>(U{0} - ua);
            } else {
                const U ub = static_cast<U>(b);
                if constexpr (op == Op::Add) bits = static_cast<U>(ua + ub);
                if constexpr (op == Op::Sub) bits = static_cast<U>(ua - ub);
                if constexpr (op == Op::Mul) {
                    const auto product = static_cast<unsigned long long>(ua) * ub;
                    bits = static_cast<U>(product);
                }
            }
            T result;
            memcpy(&result, &bits, sizeof(T));
            return result;
        }
    } else if constexpr (std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>) {
        if constexpr (op == Op::Add) return __hadd(a, b);
        if constexpr (op == Op::Sub) return __hsub(a, b);
        if constexpr (op == Op::Mul) return __hmul(a, b);
        if constexpr (op == Op::Div) return DivideHalf(a, b);
        // 取负只翻转符号位，保留 NaN 的其余位。
        if constexpr (op == Op::Neg) {
            if constexpr (std::is_same_v<T, __half>)
                return __ushort_as_half(__half_as_ushort(a) ^ 0x8000u);
            else
                return __ushort_as_bfloat16(__bfloat16_as_ushort(a) ^ 0x8000u);
        }
    } else {
        if constexpr (op == Op::Add) return a + b;
        if constexpr (op == Op::Sub) return a - b;
        if constexpr (op == Op::Mul) return a * b;
        if constexpr (op == Op::Div) return a / b;
        if constexpr (op == Op::Neg) return __uint_as_float(__float_as_uint(a) ^ 0x80000000u);
    }
}

// 每个线程写一个连续输出元素，按各自的布局读取输入，支持广播和转置视图。
template <typename T, Op op>
__global__ void ElementwiseKernel(const T* a, const T* b, T* out, int numel,
#if __CUDA_ARCH__ >= 700
                                  __grid_constant__    // 整个 grid 共用只读布局，避免每个线程复制一份。
#endif
                                  const CUDALayout a_layout,
#if __CUDA_ARCH__ >= 700
                                  __grid_constant__
#endif
                                  const CUDALayout b_layout) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const T av = a[GetNumelIndex(idx, a_layout)];
    T bv{};
    if constexpr (op != Op::Neg) bv = b[GetNumelIndex(idx, b_layout)];
    out[idx] = Calculate<T, op>(av, bv);
}

template <typename T, Op op>
void LaunchTyped(const void* a, const void* b, void* output, std::size_t numel,
                 CUDALayout a_layout, CUDALayout b_layout, unsigned blocks, unsigned threads) {
    ElementwiseKernel<T, op><<<blocks, threads>>>(static_cast<const T*>(a),
        static_cast<const T*>(b), static_cast<T*>(output), numel, a_layout, b_layout);
}

template <Op op>
void Launch(const void* a, const void* b, void* output, std::size_t numel, Dtype dtype,
            CUDALayout a_layout, CUDALayout b_layout) {
    if (numel == 0) return;
    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((numel - 1) / threads + 1);
    switch (dtype) {
        case Dtype::kFloat32: LaunchTyped<float, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kInt8: LaunchTyped<std::int8_t, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kUInt8: LaunchTyped<std::uint8_t, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kInt16: LaunchTyped<std::int16_t, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kInt32: LaunchTyped<std::int32_t, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kInt64: LaunchTyped<std::int64_t, op>(a,b,output,numel,a_layout, b_layout,blocks,threads); break;
        case Dtype::kFloat16:
            LaunchTyped<__half, op>(a, b, output, numel, a_layout, b_layout, blocks, threads);
            break;
        case Dtype::kBFloat16:
            LaunchTyped<__nv_bfloat16, op>(a, b, output, numel, a_layout, b_layout, blocks, threads);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
    CUDA_CHECK(cudaGetLastError());
}

// 开方、倒数平方根、指数和对数按输出类型选择 CUDA 数学函数。
// 半精度接口接收并返回 FP16 或 BF16，函数内部仍可能用 FP32 计算。
template <typename Input, typename Output>
__global__ void SqrtKernel(const Input* input, Output* output, std::size_t numel,
                           CUDALayout layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    const Input x = input[GetNumelIndex(i, layout)];
    if constexpr (std::is_same_v<Output, float>)
        output[i] = sqrtf(static_cast<float>(x));
    else
        output[i] = hsqrt(x);
}

template <typename Input, typename Output>
void LaunchSqrt(const void* input, void* output, std::size_t numel,
                CUDALayout layout) {
    constexpr unsigned threads = 256;
    const unsigned blocks = static_cast<unsigned>((numel - 1) / threads + 1);
    SqrtKernel<<<blocks, threads>>>(static_cast<const Input*>(input), static_cast<Output*>(output),
                                    numel, layout);
}

// 连续输入直接用 i；视图按各自的 stride 定位。输出总是连续。
template <typename In, typename Out>
__global__ void RsqrtKernel(const In* x, Out* out, std::size_t count, CUDALayout x_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    if constexpr (std::is_same_v<Out, float>)
        out[i] = rsqrtf(static_cast<float>(x[xi]));
    else
        out[i] = hrsqrt(x[xi]);
}

template <typename In, typename Out>
void LaunchRsqrt(const Tensor& x, Tensor& out) {
    LaunchUnary<In, Out, RsqrtKernel<In, Out>>(x, out);
}

// 连续输入直接用 i；视图按各自的 stride 定位。输出总是连续。
template <typename In, typename Out, bool Log>
__global__ void ExpLogKernel(const In* x, Out* out, std::size_t count, CUDALayout x_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    if constexpr (std::is_same_v<Out, float>) {
        const float v = static_cast<float>(x[xi]);
        out[i] = Log ? logf(v) : expf(v);
    } else {
        out[i] = Log ? hlog(x[xi]) : hexp(x[xi]);
    }
}

template <typename In, typename Out, bool Log>
void LaunchExpLog(const Tensor& x, Tensor& out) {
    LaunchUnary<In, Out, ExpLogKernel<In, Out, Log>>(x, out);
}


}  // namespace

void AddCUDA(const void* a, const void* b, void* output, std::size_t numel, Dtype dtype,
             CUDALayout a_layout, CUDALayout b_layout) {
    Launch<Op::Add>(a, b, output, numel, dtype, a_layout, b_layout);
}
void SubCUDA(const void* a, const void* b, void* output, std::size_t numel, Dtype dtype,
             CUDALayout a_layout, CUDALayout b_layout) {
    Launch<Op::Sub>(a, b, output, numel, dtype, a_layout, b_layout);
}
void MulCUDA(const void* a, const void* b, void* output, std::size_t numel, Dtype dtype,
             CUDALayout a_layout, CUDALayout b_layout) {
    Launch<Op::Mul>(a, b, output, numel, dtype, a_layout, b_layout);
}
void DivCUDA(const void* a, const void* b, void* output, std::size_t numel, Dtype dtype,
             CUDALayout a_layout, CUDALayout b_layout) {
    Launch<Op::Div>(a, b, output, numel, dtype, a_layout, b_layout);
}
void NegCUDA(const void* a, void* output, std::size_t numel, Dtype dtype,
             CUDALayout a_layout) {
    Launch<Op::Neg>(a, nullptr, output, numel, dtype, a_layout, CUDALayout{});
}

void SqrtCUDA(const void* input, void* output, Dtype dtype, std::size_t numel,
              CUDALayout layout) {
    if (numel == 0) return;
    switch (dtype) {
        case Dtype::kFloat32: LaunchSqrt<float, float>(input, output, numel, layout); break;
        case Dtype::kFloat16: LaunchSqrt<__half, __half>(input, output, numel, layout); break;
        case Dtype::kBFloat16: LaunchSqrt<__nv_bfloat16, __nv_bfloat16>(input, output, numel, layout); break;
        case Dtype::kInt8: LaunchSqrt<std::int8_t, float>(input, output, numel, layout); break;
        case Dtype::kUInt8: LaunchSqrt<std::uint8_t, float>(input, output, numel, layout); break;
        case Dtype::kInt16: LaunchSqrt<std::int16_t, float>(input, output, numel, layout); break;
        case Dtype::kInt32: LaunchSqrt<std::int32_t, float>(input, output, numel, layout); break;
        case Dtype::kInt64: LaunchSqrt<std::int64_t, float>(input, output, numel, layout); break;
        default: throw std::invalid_argument("sqrt: unsupported dtype");
    }
    CUDA_CHECK(cudaGetLastError());
}

void RsqrtCUDA(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchRsqrt<float, float>(x, out); break;
        case Dtype::kFloat16: LaunchRsqrt<__half, __half>(x, out); break;
        case Dtype::kBFloat16: LaunchRsqrt<__nv_bfloat16, __nv_bfloat16>(x, out); break;
        case Dtype::kInt8: LaunchRsqrt<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: LaunchRsqrt<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: LaunchRsqrt<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: LaunchRsqrt<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: LaunchRsqrt<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("rsqrt: unsupported dtype");
    }
}

template <bool Log>
static void ExpLogCUDA(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchExpLog<float, float, Log>(x, out); break;
        case Dtype::kFloat16: LaunchExpLog<__half, __half, Log>(x, out); break;
        case Dtype::kBFloat16: LaunchExpLog<__nv_bfloat16, __nv_bfloat16, Log>(x, out); break;
        case Dtype::kInt8: LaunchExpLog<std::int8_t, float, Log>(x, out); break;
        case Dtype::kUInt8: LaunchExpLog<std::uint8_t, float, Log>(x, out); break;
        case Dtype::kInt16: LaunchExpLog<std::int16_t, float, Log>(x, out); break;
        case Dtype::kInt32: LaunchExpLog<std::int32_t, float, Log>(x, out); break;
        case Dtype::kInt64: LaunchExpLog<std::int64_t, float, Log>(x, out); break;
        default: throw std::invalid_argument(Log ? "log: unsupported dtype" : "exp: unsupported dtype");
    }
}

void ExpCUDA(const Tensor& x, Tensor& out) {
    ExpLogCUDA<false>(x, out);
}

void LogCUDA(const Tensor& x, Tensor& out) {
    ExpLogCUDA<true>(x, out);
}

namespace {

template <typename T>
__global__ void RsqrtBackwardKernel(const T* x, const T* grad, T* dx,
                                      std::size_t count, CUDALayout x_layout, CUDALayout grad_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto xi = GetNumelIndex(i, x_layout);
    const auto gi = GetNumelIndex(i, grad_layout);
    const float value = static_cast<float>(x[xi]);
    const float upstream = static_cast<float>(grad[gi]);
    // y 的误差在三次连乘中被放大；先把 y 舍入到半精度会丢失梯度精度。
    const float y = rsqrtf(value);
    dx[i] = static_cast<T>(((-0.5f * y) * upstream) * y * y);
}

template <typename T>
void LaunchRsqrtBackward(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    LaunchBackward<T, RsqrtBackwardKernel<T>>(x, output_grad, dx);
}

// da = grad / b 复用前向除法。db = -grad * a / (b * b) 先用 FP32 计算两个乘积，避免半精度中间溢出。
template <typename T>
__global__ void DivBackwardKernel(const T* a, const T* b, const T* grad, T* da, T* db,
                                  std::size_t count, CUDALayout a_layout, CUDALayout b_layout,
                                  CUDALayout grad_layout) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = static_cast<float>(a[GetNumelIndex(i, a_layout)]);
    const T divisor = b[GetNumelIndex(i, b_layout)];
    const T upstream = grad[GetNumelIndex(i, grad_layout)];
    da[i] = Calculate<T, Op::Div>(upstream, divisor);
    const float y = static_cast<float>(divisor);
    const float g = static_cast<float>(upstream);
    const float numerator = -g * x;
    const float denominator = y * y;
    // FP16 的乘积用 FP32 足够。BF16/FP32 仅在乘积超出正规范围时重算。
    if constexpr (!std::is_same_v<T, __half>) {
        const bool tiny_product = fabsf(numerator) < FLT_MIN && g != 0 && x != 0;
        if (!isfinite(denominator) || denominator < FLT_MIN || !isfinite(numerator) || tiny_product) {
            const double value = (-static_cast<double>(g) * x) / (static_cast<double>(y) * y);
            db[i] = static_cast<T>(static_cast<float>(value));
            return;
        }
    }
    db[i] = static_cast<T>(numerator / denominator);
}

template <typename T>
void LaunchDivBackward(const Tensor& a, const Tensor& b, const Tensor& grad, Tensor& da, Tensor& db) {
    constexpr unsigned threads = 256;
    const auto count = a.numel();
    const auto blocks = static_cast<unsigned>((count - 1) / threads + 1);
    DivBackwardKernel<<<blocks, threads>>>(
        static_cast<const T*>(a.data_ptr()), static_cast<const T*>(b.data_ptr()),
        static_cast<const T*>(grad.data_ptr()), static_cast<T*>(da.data_ptr()),
        static_cast<T*>(db.data_ptr()), count, PackLayout(a), PackLayout(b), PackLayout(grad));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void RsqrtBackwardCUDA(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: LaunchRsqrtBackward<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: LaunchRsqrtBackward<__half>(x, output_grad, dx); break;
        case Dtype::kBFloat16: LaunchRsqrtBackward<__nv_bfloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("rsqrt backward: unsupported dtype");
    }
}

void SubBackwardCUDA(const Tensor& grad, Tensor& db) {
    // 左侧梯度直接传回，这里只计算右侧。
    neg_out(grad, db);
}

void MulBackwardCUDA(const Tensor& a, const Tensor& b, const Tensor& grad,
                     Tensor& da, Tensor& db) {
    mul_out(grad, b, da);
    mul_out(grad, a, db);
}

void DivBackwardCUDA(const Tensor& a, const Tensor& b, const Tensor& grad,
                     Tensor& da, Tensor& db) {
    if (grad.empty() || grad.shape() != a.shape() || grad.dtype() != a.dtype() || grad.device() != a.device()) {
        throw std::invalid_argument("div backward: gradient must match the output");
    }
    da.update_version();
    db.update_version();
    if (a.numel() == 0) return;
    switch (a.dtype()) {
    case Dtype::kFloat32:
        LaunchDivBackward<float>(a, b, grad, da, db);
        break;
    case Dtype::kFloat16:
        LaunchDivBackward<__half>(a, b, grad, da, db);
        break;
    case Dtype::kBFloat16:
        LaunchDivBackward<__nv_bfloat16>(a, b, grad, da, db);
        break;
    default:
        throw std::invalid_argument("div backward: unsupported dtype");
    }
}

void NegBackwardCUDA(const Tensor& grad, Tensor& dx) {
    neg_out(grad, dx);
}

void SqrtBackwardCUDA(const Tensor& x, const Tensor& grad, Tensor& dx) {
    const Tensor root = sqrt(x);
    div_out(grad, root + root, dx);
}

void ExpBackwardCUDA(const Tensor& y, const Tensor& grad, Tensor& dx) {
    mul_out(grad, y, dx);
}

void LogBackwardCUDA(const Tensor& x, const Tensor& grad, Tensor& dx) {
    div_out(grad, x, dx);
}

}  // namespace mtensor
