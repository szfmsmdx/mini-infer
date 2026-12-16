#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "ops/elementwise/kernels.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/cpu/cpu_iteration.h"
#include "backend/cpu/half_math.h"
#include "mini_infer/ops/elementwise.h"

namespace mtensor {
namespace {

// 整数按固定位宽回绕。先转无符号计算，避免有符号加法溢出。
template <typename T>
T AddWrap(T a, T b) {
    using U = std::make_unsigned_t<T>;
    const U lhs = static_cast<U>(a);
    const U rhs = static_cast<U>(b);
    const U sum = lhs + rhs;

    T result;
    std::memcpy(&result, &sum, sizeof(result));
    return result;
}

template <typename T>
T SubWrap(T a, T b) {
    using U = std::make_unsigned_t<T>;
    const U lhs = static_cast<U>(a);
    const U rhs = static_cast<U>(b);
    const U diff = lhs - rhs;

    T result;
    std::memcpy(&result, &diff, sizeof(result));
    return result;
}

template <typename T>
T MulWrap(T a, T b) {
    using U = std::make_unsigned_t<T>;
    // 无符号乘法保留低位，也避免 8/16 位运算提升为 int 后溢出。
    const auto lhs = static_cast<std::uint64_t>(a);
    const auto rhs = static_cast<std::uint64_t>(b);
    const U product = static_cast<U>(lhs * rhs);

    T result;
    std::memcpy(&result, &product, sizeof(result));
    return result;
}

// 整数除法截断到零；除零返回 0，最小值除以 -1 回绕为最小值。
template <typename T>
T DivValue(T a, T b) {
    if constexpr (std::is_integral<T>::value) {
        if (b == T{0}) {
            return T{0};
        }
        if constexpr (std::is_signed<T>::value) {
            if (a == std::numeric_limits<T>::min() && b == T{-1}) {
                return std::numeric_limits<T>::min();
            }
        }
        return static_cast<T>(a / b);
    } else {
        return a / b;
    }
}

template <typename T>
T NegValue(T value) {
    if constexpr (std::is_integral<T>::value) {
        using U = std::make_unsigned_t<T>;
        const U result = U{0} - static_cast<U>(value);

        T casted;
        std::memcpy(&casted, &result, sizeof(casted));
        return casted;
    } else {
        return -value;
    }
}

template <typename T>
void AddTypedCPU(
    const void* a, const void* b, void* output,
    ShapeView shape,
    StrideView a_stride,
    StrideView b_stride,
    StrideView output_stride
) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);
    auto* result = static_cast<T*>(output);
    ForEachOffset(shape, a_stride, b_stride, output_stride,
        [&](std::size_t a_offset, std::size_t b_offset, std::size_t output_offset) {
            if constexpr (std::is_integral<T>::value){
                result[output_offset] = AddWrap(lhs[a_offset], rhs[b_offset]);
            }else{
                result[output_offset] = lhs[a_offset] + rhs[b_offset];
            }
        });
}

enum class HalfOp { Add,
                    Sub,
                    Mul,
                    Div,
                    Sqrt };

// 所有传入的布局都连续时返回元素总数，否则返回 0，让调用方按各自的 stride 遍历。
template <typename... Strides>
std::size_t ContiguousCount(ShapeView shape, Strides... strides) {
    std::size_t count = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        if (shape[i] != 1 && ((strides[i] != count) || ...)) return 0;
        count *= static_cast<std::size_t>(shape[i]);
    }
    return count;
}

#ifdef MINI_INFER_X86_FP16
// 用 AVX-512 FP16 每轮计算 32 个元素，末尾不足 32 个时用掩码限制读写范围。
template <HalfOp op>
__attribute__((target("avx512fp16,avx512bw"))) void NativeHalf(const Float16* a, const Float16* b, Float16* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 32) {
        const __mmask32 mask = count - i >= 32 ? ~0u : (1u << (count - i)) - 1;
        const __m512h x = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(mask, a + i));
        __m512h value;
        if constexpr (op == HalfOp::Sqrt) {
            value = _mm512_sqrt_ph(x);
        } else {
            const __m512h y = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(mask, b + i));
            if constexpr (op == HalfOp::Add) value = _mm512_add_ph(x, y);
            if constexpr (op == HalfOp::Sub) value = _mm512_sub_ph(x, y);
            if constexpr (op == HalfOp::Mul) value = _mm512_mul_ph(x, y);
            if constexpr (op == HalfOp::Div) value = _mm512_maskz_div_ph(mask, x, y);
        }
        // 与 EncodeFloat16 一致：NaN 保留符号，尾数统一为 0x200。
        const __mmask32 nan = _mm512_cmp_ph_mask(value, value, _CMP_UNORD_Q);
        const __m512i bits = _mm512_castph_si512(value);
        const auto encoded = _mm512_mask_mov_epi16(bits, nan, _mm512_and_si512(bits, _mm512_set1_epi16(-512)));
        _mm512_mask_storeu_epi16(out + i, mask, encoded);
    }
}
#endif

#ifdef MINI_INFER_X86_F16C
// 读取 8 个半精度元素并转成 FP32 向量。FP16 用 F16C 转换，BF16 补零后左移 16 位。
template <typename T>
__attribute__((target("avx2,f16c")))
__m256
Load8(const T* input) {
    const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
    if constexpr (std::is_same_v<T, Float16>) return _mm256_cvtph_ps(bits);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

// 将 8 个 FP32 结果按最近偶数舍入为 FP16 或 BF16，再写回内存。
template <typename T>
__attribute__((target("avx2,f16c"))) void Store8(T* output, __m256 value) {
    __m128i encoded;
    if constexpr (std::is_same_v<T, Float16>) {
        const auto half = _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT);
        const auto nan = _mm_cmpgt_epi16(_mm_and_si128(half, _mm_set1_epi16(0x7fff)), _mm_set1_epi16(0x7c00));
        encoded = _mm_andnot_si128(_mm_and_si128(nan, _mm_set1_epi16(0x1ff)), half);
    } else {
        // 加 0x7fff 和保留位的奇偶位，再截断，实现最近偶数舍入。NaN 保留高位。
        const auto bits = _mm256_castps_si256(value);
        const auto high = _mm256_srli_epi32(bits, 16);
        const auto odd = _mm256_and_si256(high, _mm256_set1_epi32(1));
        const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
        const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        const auto nan = _mm256_castps_si256(_mm256_cmp_ps(value, value, _CMP_UNORD_Q));
        const auto quiet = _mm256_or_si256(high, _mm256_set1_epi32(0x40));
        const auto result = _mm256_blendv_epi8(rounded, quiet, nan);
        encoded = _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(output), encoded);
}

// 布局连续、元素数至少为 8 且支持 AVX2 和 F16C 时，BF16 使用此路径，FP16 仅在 NativeHalf 不可用时使用。
// AVX2 不支持原生 FP16 算术，F16C 只做格式转换，因此用 256 位寄存器容纳 8 个 FP32 元素。
// 每轮用 FP32 向量计算 8 个元素，调用方负责处理末尾不足 8 个的部分。
template <HalfOp op, typename T>
__attribute__((target("avx2,f16c"))) void WideHalf(const T* a, const T* b, T* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 8) {
        const __m256 x = Load8(a + i);
        __m256 value;
        if constexpr (op == HalfOp::Sqrt) {
            value = _mm256_sqrt_ps(x);
        } else {
            const __m256 y = Load8(b + i);
            if constexpr (op == HalfOp::Add) value = _mm256_add_ps(x, y);
            if constexpr (op == HalfOp::Sub) value = _mm256_sub_ps(x, y);
            if constexpr (op == HalfOp::Mul) value = _mm256_mul_ps(x, y);
            if constexpr (op == HalfOp::Div) value = _mm256_div_ps(x, y);
        }
        Store8(out + i, value);
    }
}
#endif

// 将两个半精度元素转为 FP32 做四则运算，再将结果转回原类型。
template <HalfOp op, typename T>
T BinaryHalfValue(T a, T b) {
    const float x = cpu::Load(a);
    const float y = cpu::Load(b);
    if constexpr (op == HalfOp::Add) return cpu::Store<T>(x + y);
    if constexpr (op == HalfOp::Sub) return cpu::Store<T>(x - y);
    if constexpr (op == HalfOp::Mul) return cpu::Store<T>(x * y);
    if constexpr (op == HalfOp::Div) return cpu::Store<T>(x / y);
}

// 连续布局下，按元素类型和 CPU 指令集选择 NativeHalf 或 WideHalf，未向量化的元素逐个计算。
template <HalfOp op, typename T>
void ContiguousHalf(const T* a, const T* b, T* out, std::size_t count) {
#ifdef MINI_INFER_X86_FP16
    if constexpr (std::is_same_v<T, Float16>) {
        if (cpu::HasAVX512FP16()) return NativeHalf<op>(a, b, out, count);
    }
#endif
    std::size_t i = 0;
#ifdef MINI_INFER_X86_F16C
    if (count >= 8 && cpu::HasAVX2() && cpu::HasF16C()) {
        i = count - count % 8;
        WideHalf<op>(a, b, out, i);
    }
#endif
    for (; i < count; ++i) {
        if constexpr (op == HalfOp::Sqrt)
            out[i] = cpu::Store<T>(std::sqrt(cpu::Load(a[i])));
        else
            out[i] = BinaryHalfValue<op>(a[i], b[i]);
    }
}

// 半精度四则运算的入口。两个输入和输出都连续时调用 ContiguousHalf，否则按各自的 stride 逐元素计算。
template <HalfOp op, typename T>
void BinaryHalfCPU(const void* a, const void* b, void* output, ShapeView shape,
                   StrideView a_stride, StrideView b_stride, StrideView output_stride) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);
    auto* result = static_cast<T*>(output);
    if (const auto count = ContiguousCount(shape, a_stride, b_stride, output_stride)) {
        return ContiguousHalf<op>(lhs, rhs, result, count);
    }
    ForEachOffset(shape, a_stride, b_stride, output_stride,
                  [&](std::size_t ai, std::size_t bi, std::size_t oi) {
                      result[oi] = BinaryHalfValue<op>(lhs[ai], rhs[bi]);
                  });
}

template <typename T>
void SubTypedCPU(
    const void* a, const void* b, void* output,
    ShapeView shape,
    StrideView a_stride,
    StrideView b_stride,
    StrideView output_stride
) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);
    auto* result = static_cast<T*>(output);
    ForEachOffset(shape, a_stride, b_stride, output_stride,
        [&](std::size_t a_offset, std::size_t b_offset, std::size_t output_offset) {
            if constexpr (std::is_integral<T>::value){
                result[output_offset] = SubWrap(lhs[a_offset], rhs[b_offset]);
            }else{
                result[output_offset] = lhs[a_offset] - rhs[b_offset];
            }
        });
}

template <typename T>
void MulTypedCPU(
    const void* a, const void* b, void* output,
    ShapeView shape,
    StrideView a_stride,
    StrideView b_stride,
    StrideView output_stride
) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);
    auto* result = static_cast<T*>(output);
    ForEachOffset(shape, a_stride, b_stride, output_stride,
        [&](std::size_t a_offset, std::size_t b_offset, std::size_t output_offset) {
            if constexpr (std::is_integral<T>::value){
                result[output_offset] = MulWrap(lhs[a_offset], rhs[b_offset]);
            }else{
                result[output_offset] = lhs[a_offset] * rhs[b_offset];
            }
        });
}

template <typename T>
void DivTypedCPU(
    const void* a, const void* b, void* output,
    ShapeView shape,
    StrideView a_stride,
    StrideView b_stride,
    StrideView output_stride
) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);
    auto* result = static_cast<T*>(output);
    ForEachOffset(shape, a_stride, b_stride, output_stride,
        [&](std::size_t a_offset, std::size_t b_offset, std::size_t output_offset) {
            if constexpr (std::is_integral<T>::value){
                result[output_offset] = DivValue(lhs[a_offset], rhs[b_offset]);
            }else{
                result[output_offset] = lhs[a_offset] / rhs[b_offset];
            }
        });
}

template <typename T>
void NegTypedCPU(const void* a, void* output, ShapeView shape,
                 StrideView a_stride,
                 StrideView output_stride) {
    const auto* input = static_cast<const T*>(a);
    auto* result = static_cast<T*>(output);
    ForEachOffset(shape, a_stride, output_stride,
        [&](std::size_t a_offset, std::size_t output_offset) {
            result[output_offset] = NegValue(input[a_offset]);
        });
}

void NegHalfCPU(const void* a, void* output, ShapeView shape,
                StrideView a_stride,
                StrideView output_stride) {
    const auto* a_bytes = static_cast<const std::byte*>(a);
    auto* output_bytes = static_cast<std::byte*>(output);
    ForEachOffset(shape, a_stride, output_stride,
        [&](std::size_t a_offset, std::size_t output_offset) {
            std::uint16_t bits;
            std::memcpy(&bits, a_bytes + a_offset * sizeof(bits), sizeof(bits));
            bits ^= 0x8000u;
            std::memcpy(output_bytes + output_offset * sizeof(bits), &bits, sizeof(bits));
        });
}

template <typename Input, typename Output>
void SqrtTypedCPU(const void* input, void* output, ShapeView shape,
                  StrideView stride) {
    if constexpr (std::is_same_v<Input, Float16> || std::is_same_v<Input, BFloat16>) {
        if (const auto count = ContiguousCount(shape, stride)) {
            return ContiguousHalf<HalfOp::Sqrt, Input>(static_cast<const Input*>(input), nullptr,
                                                       static_cast<Output*>(output), count);
        }
    }
    const auto* src = static_cast<const std::byte*>(input);
    auto* dst = static_cast<std::byte*>(output);
    ForEachOffset(shape, stride,
        [&](std::size_t offset) {
            Input value(0);
            std::memcpy(&value, src + offset * sizeof(Input), sizeof(Input));
            const Output root = cpu::Store<Output>(std::sqrt(cpu::Load(value)));
            std::memcpy(dst, &root, sizeof(Output));
            dst += sizeof(Output);
        });
}

template <typename In, typename Out>
void RsqrtTypedCPU(const Tensor& x, Tensor& result) {
    const auto* src = static_cast<const std::byte*>(x.data_ptr());
    auto* dst = static_cast<std::byte*>(result.data_ptr());
    auto write = [&](std::size_t dst_index, std::size_t x_index) {
        In value(0);
        std::memcpy(&value, src + x_index * sizeof(In), sizeof(In));
        const float y = 1.0f / std::sqrt(cpu::Load(value));
        const Out out = cpu::Store<Out>(y);
        std::memcpy(dst + dst_index * sizeof(Out), &out, sizeof(Out));
    };
    if (x.is_contiguous()) {
        const auto count = x.numel();
        for (std::size_t i = 0; i < count; ++i) write(i, i);
        return;
    }
    std::size_t index = 0;
    ForEachOffset(x.shape(), x.stride(),
        [&](std::size_t xi) {
            write(index++, xi);
        });
}

template <typename Input, typename Output, bool Log>
void ExpLogTypedCPU(const Tensor& x, Tensor& out) {
    const auto* src = static_cast<const std::byte*>(x.data_ptr());
    auto* dst = static_cast<std::byte*>(out.data_ptr());
    const auto& shape = x.shape();
    const auto& stride = x.stride();
    ForEachOffset(shape, stride,
        [&](std::size_t offset) {
            Input value(0);
            std::memcpy(&value, src + offset * sizeof(Input), sizeof(Input));
            const float v = cpu::Load(value);
            const Output result = cpu::Store<Output>(Log ? std::log(v) : std::exp(v));
            std::memcpy(dst, &result, sizeof(Output));
            dst += sizeof(Output);
        });
}

}  // namespace

void AddCPU(const void* a, const void* b, void* output, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView b_stride, StrideView output_stride) {
    switch (dtype) {
        case Dtype::kFloat16:
            BinaryHalfCPU<HalfOp::Add, Float16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kBFloat16:
            BinaryHalfCPU<HalfOp::Add, BFloat16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kFloat32:
            AddTypedCPU<float>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt8:
            AddTypedCPU<std::int8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kUInt8:
            AddTypedCPU<std::uint8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt16:
            AddTypedCPU<std::int16_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt32:
            AddTypedCPU<std::int32_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt64:
            AddTypedCPU<std::int64_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
}

void SubCPU(const void* a, const void* b, void* output, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView b_stride, StrideView output_stride) {
    switch (dtype) {
        case Dtype::kFloat16:
            BinaryHalfCPU<HalfOp::Sub, Float16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kBFloat16:
            BinaryHalfCPU<HalfOp::Sub, BFloat16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kFloat32:
            SubTypedCPU<float>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt8:
            SubTypedCPU<std::int8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kUInt8:
            SubTypedCPU<std::uint8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt16:
            SubTypedCPU<std::int16_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt32:
            SubTypedCPU<std::int32_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt64:
            SubTypedCPU<std::int64_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
}

void MulCPU(const void* a, const void* b, void* output, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView b_stride, StrideView output_stride) {
    switch (dtype) {
        case Dtype::kFloat16:
            BinaryHalfCPU<HalfOp::Mul, Float16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kBFloat16:
            BinaryHalfCPU<HalfOp::Mul, BFloat16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kFloat32:
            MulTypedCPU<float>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt8:
            MulTypedCPU<std::int8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kUInt8:
            MulTypedCPU<std::uint8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt16:
            MulTypedCPU<std::int16_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt32:
            MulTypedCPU<std::int32_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt64:
            MulTypedCPU<std::int64_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
}

void DivCPU(const void* a, const void* b, void* output, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView b_stride, StrideView output_stride) {
    switch (dtype) {
        case Dtype::kFloat16:
            BinaryHalfCPU<HalfOp::Div, Float16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kBFloat16:
            BinaryHalfCPU<HalfOp::Div, BFloat16>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kFloat32:
            DivTypedCPU<float>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt8:
            DivTypedCPU<std::int8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kUInt8:
            DivTypedCPU<std::uint8_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt16:
            DivTypedCPU<std::int16_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt32:
            DivTypedCPU<std::int32_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        case Dtype::kInt64:
            DivTypedCPU<std::int64_t>(a, b, output, shape, a_stride, b_stride, output_stride);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
}

void NegCPU(const void* a, void* output, Dtype dtype,
            ShapeView shape, StrideView a_stride,
            StrideView output_stride) {
    switch (dtype) {
        case Dtype::kFloat16:
        case Dtype::kBFloat16: NegHalfCPU(a, output, shape, a_stride, output_stride); break;
        case Dtype::kFloat32:
            NegTypedCPU<float>(a, output, shape, a_stride, output_stride);
            break;
        case Dtype::kInt8:
            NegTypedCPU<std::int8_t>(a, output, shape, a_stride, output_stride);
            break;
        case Dtype::kUInt8:
            NegTypedCPU<std::uint8_t>(a, output, shape, a_stride, output_stride);
            break;
        case Dtype::kInt16:
            NegTypedCPU<std::int16_t>(a, output, shape, a_stride, output_stride);
            break;
        case Dtype::kInt32:
            NegTypedCPU<std::int32_t>(a, output, shape, a_stride, output_stride);
            break;
        case Dtype::kInt64:
            NegTypedCPU<std::int64_t>(a, output, shape, a_stride, output_stride);
            break;
        default: throw std::invalid_argument("unsupported dtype");
    }
}

void SqrtCPU(const void* input, void* output, Dtype dtype, ShapeView shape,
             StrideView stride) {
    switch (dtype) {
        case Dtype::kFloat32: SqrtTypedCPU<float, float>(input, output, shape, stride); break;
        case Dtype::kFloat16: SqrtTypedCPU<Float16, Float16>(input, output, shape, stride); break;
        case Dtype::kBFloat16: SqrtTypedCPU<BFloat16, BFloat16>(input, output, shape, stride); break;
        case Dtype::kInt8: SqrtTypedCPU<std::int8_t, float>(input, output, shape, stride); break;
        case Dtype::kUInt8: SqrtTypedCPU<std::uint8_t, float>(input, output, shape, stride); break;
        case Dtype::kInt16: SqrtTypedCPU<std::int16_t, float>(input, output, shape, stride); break;
        case Dtype::kInt32: SqrtTypedCPU<std::int32_t, float>(input, output, shape, stride); break;
        case Dtype::kInt64: SqrtTypedCPU<std::int64_t, float>(input, output, shape, stride); break;
        default: throw std::invalid_argument("sqrt: unsupported dtype");
    }
}

void RsqrtCPU(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: RsqrtTypedCPU<float, float>(x, out); break;
        case Dtype::kFloat16: RsqrtTypedCPU<Float16, Float16>(x, out); break;
        case Dtype::kBFloat16: RsqrtTypedCPU<BFloat16, BFloat16>(x, out); break;
        case Dtype::kInt8: RsqrtTypedCPU<std::int8_t, float>(x, out); break;
        case Dtype::kUInt8: RsqrtTypedCPU<std::uint8_t, float>(x, out); break;
        case Dtype::kInt16: RsqrtTypedCPU<std::int16_t, float>(x, out); break;
        case Dtype::kInt32: RsqrtTypedCPU<std::int32_t, float>(x, out); break;
        case Dtype::kInt64: RsqrtTypedCPU<std::int64_t, float>(x, out); break;
        default: throw std::invalid_argument("rsqrt: unsupported dtype");
    }
}

template <bool Log>
static void ExpLogCPU(const Tensor& x, Tensor& out) {
    switch (x.dtype()) {
        case Dtype::kFloat32: ExpLogTypedCPU<float, float, Log>(x, out); break;
        case Dtype::kFloat16: ExpLogTypedCPU<Float16, Float16, Log>(x, out); break;
        case Dtype::kBFloat16: ExpLogTypedCPU<BFloat16, BFloat16, Log>(x, out); break;
        case Dtype::kInt8: ExpLogTypedCPU<std::int8_t, float, Log>(x, out); break;
        case Dtype::kUInt8: ExpLogTypedCPU<std::uint8_t, float, Log>(x, out); break;
        case Dtype::kInt16: ExpLogTypedCPU<std::int16_t, float, Log>(x, out); break;
        case Dtype::kInt32: ExpLogTypedCPU<std::int32_t, float, Log>(x, out); break;
        case Dtype::kInt64: ExpLogTypedCPU<std::int64_t, float, Log>(x, out); break;
        default: throw std::invalid_argument(Log ? "log: unsupported dtype" : "exp: unsupported dtype");
    }
}

void ExpCPU(const Tensor& x, Tensor& out) {
    ExpLogCPU<false>(x, out);
}

void LogCPU(const Tensor& x, Tensor& out) {
    ExpLogCPU<true>(x, out);
}

namespace {

template <typename T>
void RsqrtBackwardTypedCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    const auto* input = static_cast<const std::byte*>(x.data_ptr());
    const auto* grad = static_cast<const std::byte*>(output_grad.data_ptr());
    auto* output = static_cast<std::byte*>(dx.data_ptr());
    ForEachOffset(x.shape(), x.stride(), output_grad.stride(),
        [&](std::size_t xi, std::size_t gi) {
            T value(0), upstream(0);
            std::memcpy(&value, input + xi * sizeof(T), sizeof(T));
            std::memcpy(&upstream, grad + gi * sizeof(T), sizeof(T));
            const float y = 1.0f / std::sqrt(cpu::Load(value));
            const T result = cpu::Store<T>(((-0.5f * y) * cpu::Load(upstream)) * y * y);
            std::memcpy(output, &result, sizeof(T));
            output += sizeof(T);
        });
}

}  // namespace

void RsqrtBackwardCPU(const Tensor& x, const Tensor& output_grad, Tensor& dx) {
    switch (x.dtype()) {
        case Dtype::kFloat32: RsqrtBackwardTypedCPU<float>(x, output_grad, dx); break;
        case Dtype::kFloat16: RsqrtBackwardTypedCPU<Float16>(x, output_grad, dx); break;
        case Dtype::kBFloat16: RsqrtBackwardTypedCPU<BFloat16>(x, output_grad, dx); break;
        default: throw std::invalid_argument("rsqrt backward: unsupported dtype");
    }
}

void SubBackwardCPU(const Tensor& grad, Tensor& db) {
    // 左侧梯度直接传回，这里只计算右侧。
    neg_out(grad, db);
}

void MulBackwardCPU(const Tensor& a, const Tensor& b, const Tensor& grad,
                    Tensor& da, Tensor& db) {
    mul_out(grad, b, da);
    mul_out(grad, a, db);
}

void DivBackwardCPU(const Tensor& a, const Tensor& b, const Tensor& grad,
                    Tensor& da, Tensor& db) {
    if (grad.empty() || grad.shape() != a.shape() || grad.dtype() != a.dtype() || grad.device() != a.device()) {
        throw std::invalid_argument("div backward: gradient must match the output");
    }
    da.update_version();
    db.update_version();
    DispatchFloatingDtypes(a.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* lhs = static_cast<const T*>(a.data_ptr());
        const auto* rhs = static_cast<const T*>(b.data_ptr());
        const auto* upstream = static_cast<const T*>(grad.data_ptr());
        auto* dx = static_cast<T*>(da.data_ptr());
        auto* dy = static_cast<T*>(db.data_ptr());
        std::size_t i = 0;
        ForEachOffset(a.shape(), a.stride(), b.stride(), grad.stride(),
                      [&](std::size_t ai, std::size_t bi, std::size_t gi) {
                          const float x = cpu::Load(lhs[ai]);
                          const float y = cpu::Load(rhs[bi]);
                          const float g = cpu::Load(upstream[gi]);
                          const auto index = i++;
                          dx[index] = cpu::Store<T>(g / y);
                          const float numerator = -g * x;
                          const float denominator = y * y;
                          // FP16 的两个有限非零数相乘一定落在 FP32 正规范围内。
                          // BF16/FP32 的乘积若溢出或下溢，必须从原始操作数重算。
                          if constexpr (!std::is_same_v<T, Float16>) {
                              if (!std::isnormal(denominator) || (!std::isnormal(numerator) && g != 0 && x != 0)) {
                                  const double value = (-static_cast<double>(g) * x) / (static_cast<double>(y) * y);
                                  dy[index] = cpu::Store<T>(static_cast<float>(value));
                                  return;
                              }
                          }
                          dy[index] = cpu::Store<T>(numerator / denominator);
                      });
    });
}

void NegBackwardCPU(const Tensor& grad, Tensor& dx) {
    neg_out(grad, dx);
}

void SqrtBackwardCPU(const Tensor& x, const Tensor& grad, Tensor& dx) {
    const Tensor root = sqrt(x);
    div_out(grad, root + root, dx);
}

void ExpBackwardCPU(const Tensor& y, const Tensor& grad, Tensor& dx) {
    mul_out(grad, y, dx);
}

void LogBackwardCPU(const Tensor& x, const Tensor& grad, Tensor& dx) {
    div_out(grad, x, dx);
}

}  // namespace mtensor
