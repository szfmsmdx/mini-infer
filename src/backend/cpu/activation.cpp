#include <algorithm>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "ops/activation/kernels.h"
#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/common/silu_cache.h"
#include "backend/cpu/cpu_iteration.h"
#include "backend/cpu/half_math.h"
#include "core/runtime/parallel.h"
#include "mini_infer/ops/elementwise.h"

namespace mtensor {
namespace {

template <typename Input, typename Output>
void SigmoidTypedCPU(const Tensor& x, Tensor& out) {
    const auto* src = static_cast<const std::byte*>(x.data_ptr());
    auto* dst = static_cast<std::byte*>(out.data_ptr());
    const auto& shape = x.shape();
    const auto& stride = x.stride();
    ForEachOffset(shape, stride,
        [&](std::size_t offset) {
            Input value(0);
            std::memcpy(&value, src + offset * sizeof(Input), sizeof(Input));
            const float v = cpu::Load(value);
            const float t = std::exp(-std::abs(v));
            const Output result = cpu::Store<Output>(v >= 0.0f ? 1.0f / (1.0f + t) : t / (1.0f + t));
            std::memcpy(dst, &result, sizeof(Output));
            dst += sizeof(Output);
        });
}

template <typename Output, typename Input>
Output SiluValue(Input value) {
    const float v = cpu::Load(value);
    if (v < -80.0f) {
        // 负尾部用 double，避免 exp(x) 在乘 x 前下溢。
        const double t = std::exp(static_cast<double>(v));
        return cpu::Store<Output>(static_cast<float>(v * t / (1.0 + t)));
    }
    const float t = std::exp(-std::abs(v));
    if constexpr (std::is_same_v<Output, Float16>)
        return cpu::ScaleHalf((v >= 0.0f ? 1.0f : t) / (1.0f + t), value);
    else
        return cpu::Store<Output>(v >= 0.0f ? v / (1.0f + t) : (v * t) / (1.0f + t));
}

template <typename Input, typename Output>
void SiluTypedCPU(const Tensor& x, Tensor& out) {
    const auto* src = static_cast<const std::byte*>(x.data_ptr());
    auto* dst = static_cast<std::byte*>(out.data_ptr());
    const auto& shape = x.shape();
    const auto& stride = x.stride();
    ForEachOffset(shape, stride,
        [&](std::size_t offset) {
            Input value(0);
            std::memcpy(&value, src + offset * sizeof(Input), sizeof(Input));
            const Output result = SiluValue<Output>(value);
            std::memcpy(dst, &result, sizeof(Output));
            dst += sizeof(Output);
        });
}

SiluCache BuildSiluTable() {
    // 穷举时会遇到 NaN 和极值，避免建表改变调用线程的浮点环境和 errno。
    const int saved_errno = errno;
    std::fenv_t env{};
    std::fegetenv(&env);
    std::fesetenv(FE_DFL_ENV);

    SiluCache cache;
    for (std::size_t i = 0; i < cache.table.size(); ++i) {
        const auto value = BFloat16::from_bits(static_cast<std::uint16_t>(i));
        cache.table[i] = SiluValue<BFloat16>(value).bits;
    }

    std::fesetenv(&env);
    errno = saved_errno;
    return cache;
}

// 小张量只缓存实际出现的 BF16 值，避免一次性计算 65536 次 SiLU。
BFloat16 LookupSmallSilu(BFloat16 value) {
    struct Entry {
        std::uint16_t input;
        std::uint16_t output;
    };
    // 正负数分开索引，保留尾数和低 3 位指数；命中时核对完整编码。初始项对应 SiLU(+0)。
    constexpr int slots_per_sign = 1 << 10;
    static thread_local Entry cache[2][slots_per_sign]{};
    auto& entry = cache[value.bits >> 15][value.bits & (slots_per_sign - 1)];
    if (entry.input != value.bits) entry = {value.bits, SiluValue<BFloat16>(value).bits};
    return BFloat16::from_bits(entry.output);
}

#ifdef MINI_INFER_X86_AVX2
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
std::ptrdiff_t
MultiplyUpAVX2(BFloat16* activated, const BFloat16* up, std::ptrdiff_t count) {
    std::ptrdiff_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(activated + i));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(up + i));
        const auto product = _mm256_mul_ps(cpu::WidenBF16x8(a), cpu::WidenBF16x8(b));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(activated + i), cpu::NarrowBF16x8(product));
    }
    return i;
}
#endif

// SwiGLU 在输出中保留 SiLU 的 BF16 舍入，再原地乘 up；输出可以与 gate 重合。
void MultiplyUp(BFloat16* activated, const BFloat16* up, std::ptrdiff_t count) {
    std::ptrdiff_t i = 0;
#ifdef MINI_INFER_X86_AVX2
    if (cpu::HasAVX2()) i = MultiplyUpAVX2(activated, up, count);
#endif
    for (; i < count; ++i)
        activated[i] = cpu::Store<BFloat16>(cpu::Load(activated[i]) * cpu::Load(up[i]));
}

void ApplySiluBlock(const SiluCache& cache, const BFloat16* input, BFloat16* output,
                    const BFloat16* up, std::ptrdiff_t count) {
    std::ptrdiff_t i = 0;
    for (; i + 8 <= count; i += 8) {
        for (int j = 0; j < 8; ++j) output[i + j] = cache.lookup(input[i + j]);
    }
    for (; i < count; ++i) output[i] = cache.lookup(input[i]);
    if (up) MultiplyUp(output, up, count);
}

// 连续 BF16 输入使用默认舍入时，SiLU 和 SwiGLU 共用查表路径。
void ApplySiluBF16(const BFloat16* input, BFloat16* output, std::ptrdiff_t count, const BFloat16* up = nullptr) {
    constexpr std::ptrdiff_t min_table_elements = 1024;
    if (count < min_table_elements) {
        for (std::ptrdiff_t i = 0; i < count; ++i) output[i] = LookupSmallSilu(input[i]);
        if (up) MultiplyUp(output, up, count);
        return;
    }
    static const SiluCache cache = BuildSiluTable();
#if defined(_OPENMP) && __has_include(<omp.h>)
    // 并行按总工作量决定，分段只需对齐向量宽度，最后一段处理尾部。
    const int threads = cpu::ParallelThreads(count, cpu::kMinParallelElements);
    constexpr std::ptrdiff_t vector_width = 8;
    const auto chunk = count / threads / vector_width * vector_width;
    if (threads > 1 && chunk > 0) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int part = 0; part < threads; ++part) {
            const auto start = part * chunk;
            const auto end = part + 1 == threads ? count : start + chunk;
            ApplySiluBlock(cache, input + start, output + start, up ? up + start : nullptr, end - start);
        }
        return;
    }
#endif
    ApplySiluBlock(cache, input, output, up, count);
}

template <typename T>
void SigmoidBackwardTypedCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    const auto* input = static_cast<const std::byte*>(x.data_ptr());
    const auto* grad = static_cast<const std::byte*>(output_grad.data_ptr());
    auto* output = static_cast<std::byte*>(dx.data_ptr());
    ForEachOffset(x.shape(), x.stride(), output_grad.stride(),
        [&](std::size_t xi, std::size_t gi) {
            T value(0), upstream(0);
            std::memcpy(&value, input + xi * sizeof(T), sizeof(T));
            std::memcpy(&upstream, grad + gi * sizeof(T), sizeof(T));
            const float t = std::exp(-std::abs(cpu::Load(value)));
            const float denominator = 1.0f + t;
            T result(0);
            if constexpr (std::is_same_v<T, Float16>)
                result = cpu::ScaleHalf(t / (denominator * denominator), upstream);
            else
                result = cpu::Store<T>((cpu::Load(upstream) * t) / (denominator * denominator));
            std::memcpy(output, &result, sizeof(T));
            output += sizeof(T);
        });
}

template <typename T>
void SiluBackwardTypedCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    const auto* input = static_cast<const std::byte*>(x.data_ptr());
    const auto* grad = static_cast<const std::byte*>(output_grad.data_ptr());
    auto* output = static_cast<std::byte*>(dx.data_ptr());
    ForEachOffset(x.shape(), x.stride(), output_grad.stride(),
        [&](std::size_t xi, std::size_t gi) {
            T value(0), upstream(0);
            std::memcpy(&value, input + xi * sizeof(T), sizeof(T));
            std::memcpy(&upstream, grad + gi * sizeof(T), sizeof(T));
            const float x_value = cpu::Load(value);
            T result(0);
            if (std::is_same_v<T, float> || x_value < -80.0f) {
                // 保护导数过零时的相消和 BF16 负尾部乘大梯度前的下溢。
                const double v = x_value;
                const double t = std::exp(-std::abs(v));
                const double denom = (1.0 + t) * (1.0 + t);
                const double derivative = v >= 0.0 ? (1.0 + t + v * t) / denom
                                                   : t * ((1.0 + v) + t) / denom;
                result = cpu::Store<T>(static_cast<float>(cpu::Load(upstream) * derivative));
            } else {
                const float t = std::exp(-std::abs(x_value));
                const float denom = (1.0f + t) * (1.0f + t);
                const float derivative = x_value >= 0.0f ? (1.0f + t + x_value * t) / denom
                                                         : t * ((1.0f + x_value) + t) / denom;
                if constexpr (std::is_same_v<T, Float16>)
                    result = cpu::ScaleHalf(derivative, upstream);
                else
                    result = cpu::Store<T>(cpu::Load(upstream) * derivative);
            }
            std::memcpy(output, &result, sizeof(T));
            output += sizeof(T);
        });
}

}  // namespace

void SigmoidCPU(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: SigmoidTypedCPU<float, float>(x, out); break;
        case Dtype::kFloat16: SigmoidTypedCPU<Float16, Float16>(x, out); break;
        case Dtype::kBFloat16: SigmoidTypedCPU<BFloat16, BFloat16>(x, out); break;
        case Dtype::kInt8: SigmoidTypedCPU<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: SigmoidTypedCPU<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: SigmoidTypedCPU<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: SigmoidTypedCPU<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: SigmoidTypedCPU<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("sigmoid: unsupported dtype");
    }
}

void SiluCPU(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: SiluTypedCPU<float, float>(x, out); break;
        case Dtype::kFloat16: SiluTypedCPU<Float16, Float16>(x, out); break;
        case Dtype::kBFloat16:
            if (x.is_contiguous() && std::fegetround() == FE_TONEAREST) {
                ApplySiluBF16(static_cast<const BFloat16*>(x.data_ptr()),
                              static_cast<BFloat16*>(out.data_ptr()), x.numel());
            } else {
                SiluTypedCPU<BFloat16, BFloat16>(x, out);
            }
            break;
        case Dtype::kInt8: SiluTypedCPU<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: SiluTypedCPU<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: SiluTypedCPU<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: SiluTypedCPU<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: SiluTypedCPU<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("silu: unsupported dtype");
    }
}

void SwiGLUCPU(const Tensor& gate, const Tensor& up, Tensor& out) {
    DispatchFloatingDtypes(gate.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* g = static_cast<const T*>(gate.data_ptr());
        const auto* u = static_cast<const T*>(up.data_ptr());
        auto* y = static_cast<T*>(out.data_ptr());
        const auto count = static_cast<std::ptrdiff_t>(gate.numel());
        if constexpr (std::is_same_v<T, BFloat16>) {
            if (std::fegetround() == FE_TONEAREST) return ApplySiluBF16(g, y, count, u);
        }
        for (std::ptrdiff_t i = 0; i < count; ++i) {
            const T activated = SiluValue<T>(g[i]);
            y[i] = cpu::Store<T>(cpu::Load(activated) * cpu::Load(u[i]));
        }
    });
}

void SigmoidBackwardCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: SigmoidBackwardTypedCPU<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: SigmoidBackwardTypedCPU<Float16>(x, output_grad, dx); break;
        case Dtype::kBFloat16: SigmoidBackwardTypedCPU<BFloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("sigmoid backward: unsupported dtype");
    }
}

void SiluBackwardCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: SiluBackwardTypedCPU<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: SiluBackwardTypedCPU<Float16>(x, output_grad, dx); break;
        case Dtype::kBFloat16: SiluBackwardTypedCPU<BFloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("silu backward: unsupported dtype");
    }
}

void SoftmaxCPU(const Tensor& x, int dim, Tensor& prob) {
    const Tensor weights = (x - x.max(dim, /*keepdim=*/true)).exp();
    const Tensor sum = weights.sum(dim, /*keepdim=*/true);
    div_out(weights, sum.broadcast(x.shape()), prob);
}

void SoftmaxBackwardCPU(const Tensor& prob, const Tensor& output_grad, int dim, Tensor& dx) {
    const Tensor weighted = prob * output_grad;
    sub_out(weighted, prob * weighted.sum(dim, /*keepdim=*/true), dx);
}

}  // namespace mtensor
