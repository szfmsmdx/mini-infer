#pragma once

#include <cstddef>
#ifdef __linux__
#include <sched.h>
#include <string>
#include <vector>
#endif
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

namespace mtensor::cpu {

struct CpuCache {
    std::size_t l1_data_bytes;
    std::size_t l2_bytes;
};

// 容量只用于估算工作集。无法获取的层级返回 0。
CpuCache GetCpuCache();

#ifdef __linux__
struct PhysicalCore {
    int cpu;
    int package;
    std::string l3;
    bool efficiency = false;
};

std::vector<PhysicalCore> ReadPhysicalCores(const cpu_set_t& allowed, const std::string& sysfs,
                                            std::vector<int>& siblings);
#endif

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
#endif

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
#endif

} // namespace mtensor::cpu
