#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/cpu/half_math.h"

namespace mtensor {
namespace {

std::size_t OffsetAt(const Tensor& x, std::size_t index) {
    std::size_t offset = 0;
    for (int dim = x.dim() - 1; dim >= 0; --dim) {
        offset += index % static_cast<std::size_t>(x.size(dim)) * x.stride()[dim];
        index /= static_cast<std::size_t>(x.size(dim));
    }
    return offset;
}

#ifdef MINI_INFER_X86_AVX2
// 两组累加器交替处理相邻的 8 个特征，行末再合并为一个 FP32 平方和。
template <typename T>
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
float
SumSquaresAVX2(const T* x, int features) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    int col = 0;
    for (; col <= features - 8; col += 8) {
        __m256 values;
        if constexpr (std::is_same_v<T, float>) {
            values = _mm256_loadu_ps(x + col);
        } else {
            const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + col));
            values = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
        }
        const auto next = _mm256_add_ps(sum0, _mm256_mul_ps(values, values));
        sum0 = sum1;
        sum1 = next;
    }
    const auto sum = _mm256_add_ps(sum0, sum1);
    auto halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    float total = _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
    for (; col < features; ++col) {
        const float value = cpu::Load(x[col]);
        total += value * value;
    }
    return total;
}

// 返回首个未处理的列。
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
int
ScaleBF16AVX2(const BFloat16* x, const BFloat16* weight, BFloat16* output, int features, float inv_rms) {
    const auto inv = _mm256_set1_ps(inv_rms);
    int col = 0;
    for (; col <= features - 8; col += 8) {
        const auto x_bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + col));
        const auto w_bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + col));
        const auto values = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(x_bits), 16));
        const auto scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w_bits), 16));
        const auto product = _mm256_mul_ps(_mm256_mul_ps(values, inv), scale);
        // NaN 交给标量 EncodeBFloat16 处理，保留符号和载荷。
        if (_mm256_movemask_ps(_mm256_cmp_ps(product, product, _CMP_UNORD_Q))) break;

        // 加 0x7fff 再加保留部分的最低位，恰好居中时舍入到偶数。
        const auto bits = _mm256_castps_si256(product);
        const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        const auto bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd);
        const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + col), packed);
    }
    return col;
}
#endif

template <typename T>
void ForwardTyped(const Tensor& x, const Tensor& weight, float eps, Tensor& output) {
    const int features = weight.size(0);
    const auto rows = static_cast<std::ptrdiff_t>(x.numel() / features);
    const bool contiguous = x.is_contiguous();
    const auto stride = x.stride()[x.dim() - 1];
    const auto weight_stride = weight.stride()[0];
    const auto* values = static_cast<const T*>(x.data_ptr());
    const auto* scale = static_cast<const T*>(weight.data_ptr());
    auto* result = static_cast<T*>(output.data_ptr());
    const auto forward_row = [&](std::ptrdiff_t row) {
        const auto start = row * features;
        const auto* x_row = values + (contiguous ? start : OffsetAt(x, start));
        auto* output_row = result + start;
        float sum_squares = 0.0f;
        int col = 0;
#ifdef MINI_INFER_X86_AVX2
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, BFloat16>) {
            if (stride == 1 && features >= 8 && cpu::HasAVX2()) {
                const float total = SumSquaresAVX2(x_row, features);
                // 非有限值或接近 FP32 溢出时，按原顺序重算。
                if (total < 0x1p127f) {
                    sum_squares = total;
                    col = features;
                }
            }
        }
#endif
        for (; col < features; ++col) {
            const float value = cpu::Load(x_row[col * stride]);
            sum_squares += value * value;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_squares / features + eps);
        col = 0;
#ifdef MINI_INFER_X86_AVX2
        if constexpr (std::is_same_v<T, BFloat16>) {
            if (stride == 1 && weight_stride == 1 && features >= 8 && cpu::HasAVX2()) {
                col = ScaleBF16AVX2(x_row, scale, output_row, features, inv_rms);
            }
        }
#endif
        for (; col < features; ++col) {
            const float normalized = cpu::Load(x_row[col * stride]) * inv_rms;
            const T w = scale[col * weight_stride];
            if constexpr (std::is_same_v<T, Float16>)
                output_row[col] = cpu::ScaleHalf(normalized, w);
            else
                output_row[col] = cpu::Store<T>(normalized * cpu::Load(w));
        }
    };
#if defined(_OPENMP) && __has_include(<omp.h>)
    // 小批量直接串行；进入并行域后用固定上限分配整行，避免反复调整线程数。
    const int threads = static_cast<int>(std::min<std::ptrdiff_t>({rows, 8, omp_get_max_threads()}));
    if (x.numel() >= 8192 && threads > 1) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (std::ptrdiff_t row = 0; row < rows; ++row) forward_row(row);
        return;
    }
#endif
    for (std::ptrdiff_t row = 0; row < rows; ++row) forward_row(row);
}

template <typename T>
void BackwardTyped(const Tensor& x, const Tensor& weight, const Tensor& grad,
                   float eps, Tensor& dx, Tensor& dw) {
    const int features = weight.size(0);
    const std::size_t rows = x.numel() / features;
    const auto* values = static_cast<const T*>(x.data_ptr());
    const auto* scale = static_cast<const T*>(weight.data_ptr());
    const auto* upstream = static_cast<const T*>(grad.data_ptr());
    auto* input_grad = static_cast<T*>(dx.data_ptr());
    auto* weight_grad = static_cast<T*>(dw.data_ptr());
    std::vector<float> inv_rms(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        float sum_squares = 0.0f;
        float sum_grad_weight_x = 0.0f;
        for (int col = 0; col < features; ++col) {
            const float value = cpu::Load(values[OffsetAt(x, row * features + col)]);
            const float grad_value = cpu::Load(upstream[OffsetAt(grad, row * features + col)]);
            const float weight_value = cpu::Load(scale[col * weight.stride()[0]]);
            sum_squares += value * value;
            sum_grad_weight_x += grad_value * weight_value * value;
        }
        const float inv = 1.0f / std::sqrt(sum_squares / features + eps);
        inv_rms[row] = inv;
        // 用归一化输入计算梯度，避免先算 RMS 倒数的三次方。
        const float mean_grad_weight_x_hat = (sum_grad_weight_x / features) * inv;
        for (int col = 0; col < features; ++col) {
            const float value = cpu::Load(values[OffsetAt(x, row * features + col)]);
            const float grad_value = cpu::Load(upstream[OffsetAt(grad, row * features + col)]);
            const float weight_value = cpu::Load(scale[col * weight.stride()[0]]);
            const float x_hat = value * inv;
            const float weighted_grad = grad_value * weight_value;
            const float dx_value = (weighted_grad - x_hat * mean_grad_weight_x_hat) * inv;
            input_grad[row * features + col] = cpu::Store<T>(dx_value);
        }
    }
    for (int col = 0; col < features; ++col) {
        float total = 0.0f;
        for (std::size_t row = 0; row < rows; ++row) {
            const float value = cpu::Load(values[OffsetAt(x, row * features + col)]);
            const float grad_value = cpu::Load(upstream[OffsetAt(grad, row * features + col)]);
            total += grad_value * value * inv_rms[row];
        }
        weight_grad[col] = cpu::Store<T>(total);
    }
}

}  // namespace

void RMSNormCPU(const Tensor& x, const Tensor& weight, float eps, Tensor& output) {
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        ForwardTyped<T>(x, weight, eps, output);
    });
}

void RMSNormBackwardCPU(const Tensor& x, const Tensor& weight, const Tensor& grad,
                        float eps, Tensor& dx, Tensor& dw) {
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        BackwardTyped<T>(x, weight, grad, eps, dx, dw);
    });
}

}  // namespace mtensor
