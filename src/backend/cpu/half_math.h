#pragma once

// CPU 算子共用的半精度指令检测、转换和缩放。浮点编码规则由 dtype.h 定义。
// MINI_INFER_X86_* 决定哪些专用实现参与编译；运行时还要用 Has* 判断能否调用。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define MINI_INFER_X86_AVX2
#define MINI_INFER_X86_F16C
#if (__GNUC__ >= 12) || (defined(__clang__) && __clang_major__ >= 16)
#define MINI_INFER_X86_FP16
#define MINI_INFER_X86_BF16
#endif
#elif defined(_M_X64) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#if !defined(__clang__) || defined(__AVX2__)
#define MINI_INFER_X86_AVX2
#endif
// clang-cl 只在目标指令集启用时声明 F16C 转换和 SSE4.1 舍入常量，否则用软件转换。
#if !defined(__clang__) || (defined(__F16C__) && defined(__SSE4_1__))
#define MINI_INFER_MSVC_F16C
#endif
#endif

#include "mini_infer/core/tensor/dtype.h"

namespace mtensor::cpu {

#ifdef MINI_INFER_X86_AVX2
inline bool HasAVX2() {
#ifdef _MSC_VER
    static const bool supported = [] {
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        constexpr int required = (1 << 27) | (1 << 28); // OSXSAVE、AVX
        if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
    return supported;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
inline __m256
WidenBF16x8(__m128i bits) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

// 加 0x7fff 和保留位的奇偶位，再截断，实现最近偶数舍入。NaN 保留高位。
#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
inline __m128i
NarrowBF16x8(__m256 value) {
    const auto bits = _mm256_castps_si256(value);
    const auto high = _mm256_srli_epi32(bits, 16);
    const auto odd = _mm256_and_si256(high, _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const auto nan = _mm256_castps_si256(_mm256_cmp_ps(value, value, _CMP_UNORD_Q));
    const auto quiet = _mm256_or_si256(high, _mm256_set1_epi32(0x40));
    const auto result = _mm256_blendv_epi8(rounded, quiet, nan);
    return _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
}
#endif

// F16C 只负责 FP16 与 FP32 之间的转换，不提供 FP16 算术。
// GCC/Clang 只给专用函数设置 target，避免通用路径也依赖这些指令。
#ifdef MINI_INFER_X86_F16C
inline bool HasF16C() {
    // 首次调用时确认 AVX 可用且 CPU 支持 F16C，缓存结果，避免逐元素执行 CPUID。
    static const bool supported = [] {
        unsigned a, b, c, d;
        return __builtin_cpu_supports("avx") && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
    }();
    return supported;
}

// FP16 矩阵乘法转成 FP32 累加，只需 AVX-512F，无需 AVX-512 FP16 算术。
inline bool HasAVX512F() {
    return __builtin_cpu_supports("avx512f");
}

// 使用 F16C 将 FP16 编码转换为 FP32。
__attribute__((target("f16c"))) inline float Widen(std::uint16_t bits) {
    return _cvtsh_ss(bits);
}

// FP32 转 FP16 时取最近值，恰好居中时取偶数，与 EncodeFloat16 一致。
__attribute__((target("f16c"))) inline std::uint16_t Narrow(float value) {
    return _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT);
}
#elif defined(MINI_INFER_MSVC_F16C)
inline bool HasF16C() {
    static const bool supported = [] {
        int info[4];
        __cpuid(info, 1);
        constexpr int required = (1 << 27) | (1 << 28) | (1 << 29); // OSXSAVE、AVX、F16C
        // 确认 OSXSAVE 后才能读取 XCR0。位 1、2 表示系统已启用 XMM 和 YMM 状态。
        return (info[2] & required) == required && (_xgetbv(0) & 6) == 6;
    }();
    return supported;
}

// MSVC 用向量指令转换最低位元素。禁止内联，确保 F16C 指令留在专用函数中。
__declspec(noinline) inline float Widen(std::uint16_t bits) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

__declspec(noinline) inline std::uint16_t Narrow(float value) {
    return static_cast<std::uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT)));
}
#endif

#ifdef MINI_INFER_X86_BF16
// Matmul 用 BF16 点积、FP32 累加。CPUID(7, 1) 的 EAX[5] 标识 AVX-512 BF16。
inline bool HasAVX512BF16() {
    static const bool supported = [] {
        unsigned a, b, c, d;
        return __builtin_cpu_supports("avx512bw") && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 5));
    }();
    return supported;
}
#endif

#ifdef MINI_INFER_X86_FP16
// 逐元素内核用 AVX-512 BW 掩码读写 16 位元素，用 AVX-512 FP16（CPUID(7, 0) 的 EDX[23]）做算术。
inline bool HasAVX512FP16() {
    static const bool supported = [] {
        unsigned a, b, c, d;
        return __builtin_cpu_supports("avx512bw") && __get_cpuid_count(7, 0, &a, &b, &c, &d) && (d & (1u << 23));
    }();
    return supported;
}

// Float16 保存原始编码，_Float16 执行原生乘法。memcpy 只复制位模式，不做数值转换。
__attribute__((target("avx512fp16"))) inline Float16 MultiplyHalf(float value, Float16 scale) {
    _Float16 factor;
    std::memcpy(&factor, &scale.bits, sizeof(factor));
    const _Float16 product = static_cast<_Float16>(value) * factor;
    std::uint16_t bits;
    std::memcpy(&bits, &product, sizeof(bits));
    return Float16::from_bits(bits);
}
#endif

// 输入指向一个 FP16 元素，不要求 SIMD 对齐。没有 F16C 时复用 dtype.h 的软件转换。
inline float DecodeHalf(const void* element) {
#if defined(MINI_INFER_X86_F16C) || defined(MINI_INFER_MSVC_F16C)
    if (HasF16C()) {
        std::uint16_t bits;
        std::memcpy(&bits, element, sizeof(bits));
        return Widen(bits);
    }
#endif
    return DecodeFloat16(element);
}

inline std::uint16_t EncodeHalf(float value) {
#if defined(MINI_INFER_X86_F16C) || defined(MINI_INFER_MSVC_F16C)
    // 硬件转换可能保留 NaN 载荷；走软件路径以统一为带原符号的 quiet NaN。
    if (HasF16C() && !std::isnan(value)) return Narrow(value);
#endif
    return EncodeFloat16(value);
}

// 算子使用 FP32 中间量时，Load 将输入转为 float，Store<T> 将结果转回目标类型。
// 只有 Float16 需要选择 F16C 路径，BFloat16 等类型沿用自身的转换规则。
template <typename T>
inline float Load(T value) {
    if constexpr (std::is_same_v<T, Float16>) return DecodeHalf(&value.bits);
    return static_cast<float>(value);
}

template <typename T>
inline T Store(float value) {
    if constexpr (std::is_same_v<T, Float16>) return Float16::from_bits(EncodeHalf(value));
    return static_cast<T>(value);
}

// 例如 SiLU 反向中，value 是 FP32 导数，scale 是 FP16 上游梯度。
// 极小导数若先舍入为 0，即使乘以大梯度后本可表示，结果也会丢失。
inline Float16 ScaleHalf(float value, Float16 scale) {
#ifdef MINI_INFER_X86_FP16
    // 2^-14 和 65504 分别是 FP16 最小正规正数和最大有限值。
    if (HasAVX512FP16() && std::abs(value) >= 0x1p-14f && std::abs(value) <= 65504.0f) {
        const auto product = MultiplyHalf(value, scale);
        // 去掉符号位后，只接受从最小正规数 (0x0400) 到最大有限值 (0x7bff) 之前的结果。
        // 在上下限附近用原始 value 重算，避免提前舍入掩盖下溢或溢出。
        const auto magnitude = product.bits & 0x7fffu;
        if (magnitude >= 0x0400u && magnitude < 0x7bffu) return product;
    }
#endif
    return Store<Float16>(value * Load(scale));
}

} // namespace mtensor::cpu
