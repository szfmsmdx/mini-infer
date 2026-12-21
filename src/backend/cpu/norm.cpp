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
#if defined(_OPENMP) && __has_include(<omp.h>)
    // 按行并行，不拆分行内归约。每个线程至少分到约 4096 个元素。
    const auto max_threads = std::min<std::ptrdiff_t>({rows, 8, omp_get_max_threads()});
    const int threads = static_cast<int>(std::clamp<std::ptrdiff_t>(x.numel() / 4096, 1, max_threads));
#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
#endif
    for (std::ptrdiff_t row = 0; row < rows; ++row) {
        const auto start = row * features;
        const auto* x_row = values + (contiguous ? start : OffsetAt(x, start));
        auto* output_row = result + start;
        float sum_squares = 0.0f;
        for (int col = 0; col < features; ++col) {
            const float value = cpu::Load(x_row[col * stride]);
            sum_squares += value * value;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_squares / features + eps);
        for (int col = 0; col < features; ++col) {
            const float normalized = cpu::Load(x_row[col * stride]) * inv_rms;
            const T w = scale[col * weight_stride];
            if constexpr (std::is_same_v<T, Float16>)
                output_row[col] = cpu::ScaleHalf(normalized, w);
            else
                output_row[col] = cpu::Store<T>(normalized * cpu::Load(w));
        }
    }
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
