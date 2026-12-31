#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ops/matmul/kernels.h"
#include "backend/cpu/half_math.h"
#include "core/runtime/cpu_info.h"
#include "core/runtime/parallel.h"
#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {
namespace {

#ifdef MINI_INFER_X86_AVX2
constexpr int kAVX2Rows = 4;
constexpr int kBF16Rows = 8;

bool UseBF16Pairs() {
#ifdef MINI_INFER_X86_BF16
    return cpu::HasAVX512BF16();
#else
    return false;
#endif
}

// 预打包改变了累加顺序。只接受 0 和绝对值在 [2^-56, 2^48) 的数。
// 此时乘积不会落入次正规区，最多 INT_MAX 项的绝对值之和仍小于 2^127。
#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
bool
CanAccumulatePacked(const void* source, std::size_t count) {
    // 文件映射不保证 BF16 对齐，按字节读，尾部也不解引用未对齐的指针。
    const auto* bytes = static_cast<const unsigned char*>(source);
    constexpr int low = (127 - 56) << 7;
    constexpr int high = (127 + 48) << 7;
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m256i bits;
        std::memcpy(&bits, bytes + i * sizeof(BFloat16), sizeof(bits));
        const auto mag = _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff));
        const auto tiny = _mm256_and_si256(_mm256_cmpgt_epi16(mag, _mm256_setzero_si256()),
                                           _mm256_cmpgt_epi16(_mm256_set1_epi16(low), mag));
        const auto large = _mm256_cmpgt_epi16(mag, _mm256_set1_epi16(high - 1));
        if (_mm256_movemask_epi8(_mm256_or_si256(tiny, large))) return false;
    }
    for (; i < count; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes + i * sizeof(BFloat16), sizeof(bits));
        const int mag = bits & 0x7fff;
        if (mag && (mag < low || mag >= high)) return false;
    }
    return true;
}

// 每个 K 位置连续放 16 列。VDPBF16PS 一次消费同一列相邻的两个 BF16。
template <int Group>
void PackLinearWeight(const unsigned char* source, BFloat16* packed, std::size_t n, std::size_t k) {
    const auto panels = n / kPackedColumns;
#if defined(_OPENMP) && __has_include(<omp.h>)
    const int threads = cpu::ParallelThreads(n * k, cpu::kMinParallelElements);
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
#endif
    for (std::int64_t block = 0; block < static_cast<std::int64_t>(panels); ++block) {
        const auto offset = static_cast<std::size_t>(block) * kPackedColumns * k;
        for (std::size_t p = 0; p < k; p += Group) {
            for (int j = 0; j < kPackedColumns; ++j) {
                std::memcpy(packed + offset + p * kPackedColumns + j * Group,
                            source + (offset + j * k + p) * sizeof(BFloat16), Group * sizeof(BFloat16));
            }
        }
    }
}

#ifdef MINI_INFER_X86_BF16
template <int Rows>
__attribute__((target("avx512f,avx512bf16"))) void PackedTileBF16(const BFloat16* x, const BFloat16* w, BFloat16* y, std::size_t k, std::size_t n, int rows) {
    __m512 sums[Rows] = {};
    const BFloat16* input[Rows];
    // 尾块缺少的行借用最后一行，写回时仅保留有效行。
    for (int r = 0; r < Rows; ++r) input[r] = x + std::min(r, rows - 1) * k;
    for (std::size_t p = 0; p < k; p += 2) {
        const auto rhs = reinterpret_cast<__m512bh>(_mm512_loadu_si512(w + p * kPackedColumns));
        for (int r = 0; r < Rows; ++r) {
            int pair;
            std::memcpy(&pair, input[r] + p, sizeof(pair));
            const auto lhs = reinterpret_cast<__m512bh>(_mm512_set1_epi32(pair));
            sums[r] = _mm512_dpbf16_ps(sums[r], lhs, rhs);
        }
    }
    for (int r = 0; r < rows; ++r) {
        const auto result = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(sums[r]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + r * n), result);
    }
}
#endif

template <int Rows>
#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
void
PackedTileAVX2(const BFloat16* x, const BFloat16* w, BFloat16* y, std::size_t k, std::size_t n, int rows) {
    __m256 lo[Rows] = {}, hi[Rows] = {};
    const BFloat16* input[Rows];
    for (int r = 0; r < Rows; ++r) input[r] = x + std::min(r, rows - 1) * k;
    for (std::size_t p = 0; p < k; ++p) {
        const auto* rhs = w + p * kPackedColumns;
        const auto weight_lo = cpu::WidenBF16x8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs)));
        const auto weight_hi = cpu::WidenBF16x8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + 8)));
        for (int r = 0; r < Rows; ++r) {
            const auto lhs = _mm256_set1_ps(cpu::Load(input[r][p]));
            lo[r] = _mm256_add_ps(lo[r], _mm256_mul_ps(lhs, weight_lo));
            hi[r] = _mm256_add_ps(hi[r], _mm256_mul_ps(lhs, weight_hi));
        }
    }
    for (int r = 0; r < rows; ++r) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + r * n), cpu::NarrowBF16x8(lo[r]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + r * n + 8), cpu::NarrowBF16x8(hi[r]));
    }
}

// 单 token 只计算一行。其余小批次按 2、4、8 行选择最小可用分块。
template <int Rows>
void ProjectPacked(const BFloat16* input, const BFloat16* weight, BFloat16* result,
                   int m, std::size_t k, std::size_t n, bool packed_in_pairs) {
    const int blocks = 1 + (m - 1) / Rows;
    const auto panels = n / kPackedColumns;
#if defined(_OPENMP) && __has_include(<omp.h>)
    const int threads = cpu::ParallelThreads(m * k * n, cpu::kMinParallelMultiplyAdds);
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads) if (threads > 1)
#endif
    for (std::int64_t j = 0; j < static_cast<std::int64_t>(panels); ++j) {
        for (int i = 0; i < blocks; ++i) {
            const int row = i * Rows;
            const int rows = std::min(Rows, m - row);
            const auto col = j * kPackedColumns;
#ifdef MINI_INFER_X86_BF16
            if (packed_in_pairs) {
                PackedTileBF16<Rows>(input + row * k, weight + col * k, result + row * n + col, k, n, rows);
                continue;
            }
#else
            (void)packed_in_pairs;
#endif
            PackedTileAVX2<Rows>(input + row * k, weight + col * k, result + row * n + col, k, n, rows);
        }
    }
}

void ProjectPackedRows(const BFloat16* input, const BFloat16* weight, BFloat16* result,
                       int m, std::size_t k, std::size_t n, bool packed_in_pairs) {
    if (m == 1) return ProjectPacked<1>(input, weight, result, m, k, n, packed_in_pairs);
    if (m == 2) return ProjectPacked<2>(input, weight, result, m, k, n, packed_in_pairs);
    if (!packed_in_pairs || m <= kAVX2Rows) {
        return ProjectPacked<kAVX2Rows>(input, weight, result, m, k, n, packed_in_pairs);
    }
    ProjectPacked<kBF16Rows>(input, weight, result, m, k, n, packed_in_pairs);
}
#endif

// 异常行按原始 K 顺序做 FP32 累加，直接读取 [N/16, K/group, 16, group]。
void ProjectPackedRowScalar(const BFloat16* input, const BFloat16* weight, BFloat16* result,
                            std::size_t k, std::size_t n, int group) {
    for (std::size_t col = 0; col < n; col += kPackedColumns) {
        const auto* panel = weight + col * k;
        float sums[kPackedColumns] = {};
        for (std::size_t p = 0; p < k; p += group) {
            const auto* block = panel + p * kPackedColumns;
            for (int g = 0; g < group; ++g) {
                const float value = cpu::Load(input[p + g]);
                for (int j = 0; j < kPackedColumns; ++j) {
                    sums[j] += value * cpu::Load(block[j * group + g]);
                }
            }
        }
        std::transform(sums, sums + kPackedColumns, result + col, cpu::Store<BFloat16>);
    }
}

} // namespace

bool TryPackLinearWeightCPU(DeviceContext&, const void* source, Tensor& weight) {
#ifdef MINI_INFER_X86_AVX2
    if (!cpu::HasAVX2()) return false;
    const int n = weight.size(0), k = weight.size(1);
    const int group = UseBF16Pairs() ? 2 : 1;
    if (k % group || !CanAccumulatePacked(source, weight.numel())) return false;

    // 连续参数的 reshape 只创建视图。所有回退条件都在写入前判定。
    weight = weight.reshape({n / kPackedColumns, k / group, kPackedColumns, group});
    const auto* bytes = static_cast<const unsigned char*>(source);
    auto* dst = static_cast<BFloat16*>(weight.data_ptr());
    if (group == 2)
        PackLinearWeight<2>(bytes, dst, n, k);
    else
        PackLinearWeight<1>(bytes, dst, n, k);
    return true;
#else
    (void)source;
    (void)weight;
    return false;
#endif
}

void PackedMatmulCPU(const Tensor& x, const Tensor& packed, Tensor& output) {
    const int m = x.size(0), group = packed.size(3);
    const std::size_t k = x.size(1), n = output.size(1);
    const auto* input = static_cast<const BFloat16*>(x.data_ptr());
    const auto* weight = static_cast<const BFloat16*>(packed.data_ptr());
    auto* result = static_cast<BFloat16*>(output.data_ptr());
#ifdef MINI_INFER_X86_AVX2
    const bool packed_in_pairs = group == 2;
    if (cpu::HasAVX2() && packed_in_pairs == UseBF16Pairs()) {
        // 正常行合并成连续区间，其他请求的极端值不改变本行的累加顺序。
        int first = 0;
        for (int row = 0; row < m; ++row) {
            if (CanAccumulatePacked(input + row * k, k)) continue;
            if (row > first) {
                ProjectPackedRows(input + first * k, weight, result + first * n, row - first, k, n, packed_in_pairs);
            }
            ProjectPackedRowScalar(input + row * k, weight, result + row * n, k, n, group);
            first = row + 1;
        }
        if (first < m) {
            ProjectPackedRows(input + first * k, weight, result + first * n, m - first, k, n, packed_in_pairs);
        }
        return;
    }
#endif
    for (int row = 0; row < m; ++row) {
        ProjectPackedRowScalar(input + row * k, weight, result + row * n, k, n, group);
    }
}

} // namespace mtensor
