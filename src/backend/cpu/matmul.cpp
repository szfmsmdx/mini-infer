#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "ops/matmul/kernels.h"
#include "backend/cpu/half_math.h"
#include "core/runtime/cpu_info.h"
#include "core/runtime/parallel.h"
#include "mini_infer/ops/matmul.h"

namespace mtensor {
namespace {

template <typename U>
void MatmulInteger(const void* a, const void* b, void* output, int m, int k, int n,
                   StrideView a_stride, StrideView b_stride) {
    // 用对应的无符号类型访问有符号整数的存储，实现按位宽回绕的运算。
    using Acc = std::conditional_t<(sizeof(U) < sizeof(std::uint32_t)), std::uint32_t, U>;
    const auto* a_data = static_cast<const U*>(a);
    const auto* b_data = static_cast<const U*>(b);
    auto* output_data = static_cast<U*>(output);
    for (int i = 0; i < m; ++i) {
        auto* output_row = output_data + static_cast<std::size_t>(i) * n;
        std::fill_n(output_row, n, U{0});
        for (int p = 0; p < k; ++p) {
            const Acc a_value = a_data[i * a_stride[0] + p * a_stride[1]];
            const auto* b_row = b_data + p * b_stride[0];
            for (int j = 0; j < n; ++j) {
                output_row[j] = static_cast<U>(output_row[j] + a_value * b_row[j * b_stride[1]]);
            }
        }
    }
}

#ifdef MINI_INFER_X86_F16C
// FP16 的 16 列和 8 列实现共用此函数。B 的列步长不为 1 或末块不足 lanes 列时，
// 将每行的 width 个有效元素排到连续的 lanes 个位置中，供 A 的所有行复用。写回时只取有效列。
void PackHalfColumns(const Float16* block, StrideView bs, std::size_t k, std::size_t width,
                     std::size_t lanes, std::vector<Float16>& packed) {
    packed.resize(k * lanes, Float16(0));
    for (std::size_t p = 0; p < k; ++p) {
        for (std::size_t lane = 0; lane < width; ++lane) {
            packed[p * lanes + lane] = block[p * bs[0] + lane * bs[1]];
        }
    }
}

// FP16 重载用 AVX-512F 将 16 个 FP16 元素转为 FP32，无需 AVX-512 FP16 算术指令。
// 每轮广播 A[i, p]，与 B 第 p 行的 16 列做乘加。沿 K 维累加完再按目标精度写回。
template <typename Out>
__attribute__((target("avx512f"))) void MatmulAVX512(const Float16* a, const Float16* b, Out* output,
                                                     std::size_t m, std::size_t k, std::size_t n, StrideView as, StrideView bs) {
    std::vector<Float16> packed;
    for (std::size_t j = 0; j < n; j += 16) {
        const auto width = std::min<std::size_t>(16, n - j);
        const auto* block = b + j * bs[1];
        auto step = bs[0];
        if (bs[1] != 1 || width != 16) {
            PackHalfColumns(block, bs, k, width, 16, packed);
            block = packed.data();
            step = 16;
        }
        for (std::size_t i = 0; i < m; ++i) {
            __m512 sum = _mm512_setzero_ps();
            for (std::size_t p = 0; p < k; ++p) {
                const auto lhs = _mm256_set1_epi16(static_cast<short>(a[i * as[0] + p * as[1]].bits));
                const auto rhs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + p * step));
                sum = _mm512_fmadd_ps(_mm512_cvtph_ps(lhs), _mm512_cvtph_ps(rhs), sum);
            }
            auto* dst = output + i * n + j;
            if constexpr (std::is_same_v<Out, Float16>) {
                const auto values = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                std::memcpy(dst, &values, width * sizeof(Float16));
            } else if constexpr (std::is_same_v<Out, float>) {
                _mm512_mask_storeu_ps(dst, static_cast<__mmask16>((1u << width) - 1), sum);
            } else {
                float values[16];
                _mm512_storeu_ps(values, sum);
                std::transform(values, values + width, dst, cpu::Store<Out>);
            }
        }
    }
}

// FP16 的 8 列回退路径。F16C 负责 FP16 与 FP32 互转，AVX 用 FP32 做乘法和累加。
template <typename Out>
__attribute__((target("avx,f16c"))) void MatmulF16C(const Float16* a, const Float16* b, Out* output,
                                                    std::size_t m, std::size_t k, std::size_t n, StrideView as, StrideView bs) {
    std::vector<Float16> packed;
    for (std::size_t j = 0; j < n; j += 8) {
        const auto width = std::min<std::size_t>(8, n - j);
        const auto* block = b + j * bs[1];
        auto step = bs[0];
        if (bs[1] != 1 || width != 8) {
            PackHalfColumns(block, bs, k, width, 8, packed);
            block = packed.data();
            step = 8;
        }
        for (std::size_t i = 0; i < m; ++i) {
            __m256 sum = _mm256_setzero_ps();
            for (std::size_t p = 0; p < k; ++p) {
                const auto lhs = _mm256_set1_ps(_cvtsh_ss(a[i * as[0] + p * as[1]].bits));
                const auto rhs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + p * step));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(lhs, _mm256_cvtph_ps(rhs)));
            }
            auto* dst = output + i * n + j;
            if constexpr (std::is_same_v<Out, Float16>) {
                const auto values = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                std::memcpy(dst, &values, width * sizeof(Float16));
            } else if constexpr (std::is_same_v<Out, float>) {
                std::memcpy(dst, &sum, width * sizeof(float));
            } else {
                float values[8];
                _mm256_storeu_ps(values, sum);
                std::transform(values, values + width, dst, cpu::Store<Out>);
            }
        }
    }
}
#endif

#ifdef MINI_INFER_X86_AVX2
#ifdef MINI_INFER_X86_BF16
constexpr int kBF16Vector = 32;
constexpr int kBF16Tile = 4;
// VDPBF16PS 会把次正规输入和结果清零。非零操作数的绝对值均 >= 2^-56 时，
// 每个 BF16 值都是 2^-63 的整数倍，乘积及相消后的和都不会落入 FP32 次正规区。
constexpr unsigned kTinyBF16 = (127 - 56) << 7;

// 返回首个含极小值的行号，未找到时返回 rows。仅用于 K 连续且长度为 32 倍数的投影。
__attribute__((target("avx512f,avx512bw"))) int FirstTinyBF16Row(const BFloat16* data, int rows,
                                                                 std::size_t k, std::size_t stride) {
    for (int i = 0; i < rows; ++i) {
        const auto* row = data + i * stride;
        for (std::size_t p = 0; p < k; p += kBF16Vector) {
            const auto bits = _mm512_loadu_si512(row + p);
            const auto mag = _mm512_and_si512(bits, _mm512_set1_epi16(0x7fff));
            // ±0 的绝对值编码减 1 后回绕为 0xffff，不会被判为极小值。
            const auto minus_one = _mm512_sub_epi16(mag, _mm512_set1_epi16(1));
            if (_mm512_cmplt_epu16_mask(minus_one, _mm512_set1_epi16(kTinyBF16 - 1))) return i;
        }
    }
    return rows;
}

float DotBF16(const BFloat16* x, const BFloat16* w, std::size_t k) {
    float value = 0;
    for (std::size_t p = 0; p < k; ++p) value += cpu::Load(x[p]) * cpu::Load(w[p]);
    return value;
}

// 同一段输入供多列复用，同一段权重供多行复用。行块大小决定 K 维的归约分组。
template <int Rows, int Cols, typename Out>
__attribute__((target("avx512f,avx512bf16"))) void ProjectBF16Columns(
    const BFloat16* x, const BFloat16* w, Out* output, std::size_t k, std::size_t n,
    std::size_t x_stride, std::size_t w_stride, int width) {
    // 单行或双行时沿 K 交替累加两组，缩短点积的依赖链。
    constexpr int groups = Rows <= 2 ? 2 : 1;
    for (int j = 0; j < width; j += Cols) {
        const auto* weight = w + j * w_stride;
        __m512 sums[Rows][Cols][groups] = {};
        for (std::size_t p = 0; p < k; p += groups * kBF16Vector) {
            for (int g = 0; g < groups; ++g) {
                const auto offset = p + g * kBF16Vector;
                if (offset >= k) break;
                __m512bh rhs[Cols];
                for (int c = 0; c < Cols; ++c) {
                    rhs[c] = reinterpret_cast<__m512bh>(_mm512_loadu_si512(weight + c * w_stride + offset));
                }
                for (int r = 0; r < Rows; ++r) {
                    const auto lhs = reinterpret_cast<__m512bh>(_mm512_loadu_si512(x + r * x_stride + offset));
                    for (int c = 0; c < Cols; ++c) {
                        sums[r][c][g] = _mm512_dpbf16_ps(sums[r][c][g], lhs, rhs[c]);
                    }
                }
            }
        }
        // 在处理舍入和溢出分支前完成归约，避免把整组向量暂存到栈上。
        float values[Rows][Cols];
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Cols; ++c) {
                auto sum = sums[r][c][0];
                if constexpr (groups == 2) sum = _mm512_add_ps(sum, sums[r][c][1]);
                values[r][c] = _mm512_reduce_add_ps(sum);
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int c = 0; c < Cols; ++c) {
                float value = values[r][c];
                if (!std::isfinite(value)) value = DotBF16(x + r * x_stride, weight + c * w_stride, k);
                output[r * n + j + c] = cpu::Store<Out>(value);
            }
        }
    }
}

template <int Rows, typename Out>
void ProjectBF16Tile(const BFloat16* x, const BFloat16* w, Out* output, std::size_t k, std::size_t n,
                     std::size_t x_stride, std::size_t w_stride, int width) {
    int full = 0;
    // 4×4 块用 16 个向量累加器。每步只读 4 段输入和 4 段权重，更新 16 个点积。
    constexpr int tile = kBF16Tile;
    if constexpr (Rows >= tile) {
        full = width / tile * tile;
        for (int r = 0; r < Rows && full > 0; r += tile) {
            ProjectBF16Columns<tile, tile>(x + r * x_stride, w, output + r * n, k, n, x_stride, w_stride, full);
        }
    }
    // 不满 4 行或 4 列时，沿用单列点积。
    if (full < width) {
        ProjectBF16Columns<Rows, 1>(x, w + full * w_stride, output + full, k, n, x_stride, w_stride, width - full);
    }
}
#endif

// 临时激活的每一行都从 AVX2 向量边界开始，点积只读前 K 个元素。
constexpr std::size_t kVectorFloats = 8;
std::size_t ProjectionStride(std::size_t k) {
    return (k + kVectorFloats - 1) / kVectorFloats * kVectorFloats;
}

// 同一组 BF16 权重只展开一次，供多行输入复用。固定 8 个向量累加器，
// 单行时沿 K 展开 8 组，满 8 行时每行用 1 组。
template <int Rows, typename Out>
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
void
ProjectBF16Tile(const float* x, const BFloat16* w, Out* output,
                std::size_t k, std::size_t n, std::size_t input_stride, std::size_t w_stride, int width) {
    constexpr int groups = 8 / Rows;
    for (int j = 0; j < width; ++j) {
        const auto* weight = w + j * w_stride;
        __m256 sums[Rows][groups] = {};
        std::size_t p = 0;
        for (; p + 8 * groups <= k; p += 8 * groups) {
            for (int g = 0; g < groups; ++g) {
                const auto offset = p + 8 * g;
                const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + offset));
                const auto values = cpu::WidenBF16x8(bits);
                for (int r = 0; r < Rows; ++r) {
                    const auto input = _mm256_load_ps(x + r * input_stride + offset);
                    sums[r][g] = _mm256_add_ps(sums[r][g], _mm256_mul_ps(input, values));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            const auto* row = x + r * input_stride;
            auto sum = sums[r][0];
            for (int g = 1; g < groups; ++g) sum = _mm256_add_ps(sum, sums[r][g]);
            std::size_t tail = p;
            for (; tail + 8 <= k; tail += 8) {
                const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight + tail));
                const auto values = cpu::WidenBF16x8(bits);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_load_ps(row + tail), values));
            }
            auto halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
            float value = _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
            // 分组求和可能在正负项抵消前溢出，此时按原顺序重算点积。
            if (!std::isfinite(value)) {
                value = 0;
                tail = 0;
            }
            for (; tail < k; ++tail) value += row[tail] * cpu::Load(weight[tail]);
            output[r * n + j] = cpu::Store<Out>(value);
        }
    }
}

// 在线程分到的矩形内按列分块，使相邻行组复用同一段权重。
template <typename Input, typename Out>
void ProjectBF16Block(const Input* x, const BFloat16* w, Out* output, int rows, int columns,
                      std::size_t k, std::size_t n, std::size_t input_stride, std::size_t w_stride,
                      int tile_columns = 32) {
    for (int j = 0; j < columns;) {
        int width = std::min(tile_columns, columns - j);
        const auto* weight = w + j * w_stride;
#ifdef MINI_INFER_X86_BF16
        if constexpr (std::is_same_v<Input, BFloat16>) {
            // 各线程只检查自己的权重。先算连续的正常列，仅极小值所在列按原顺序累加。
            width = FirstTinyBF16Row(weight, width, k, w_stride);
            if (width == 0) {
                for (int i = 0; i < rows; ++i) {
                    output[i * n + j] = cpu::Store<Out>(DotBF16(x + i * input_stride, weight, k));
                }
                ++j;
                continue;
            }
        }
#endif
        for (int i = 0; i < rows;) {
            const auto* src = x + i * input_stride;
            auto* dst = output + i * n + j;
            const int left = rows - i;
            if (left >= 8) {
                ProjectBF16Tile<8>(src, weight, dst, k, n, input_stride, w_stride, width);
                i += 8;
            } else if (left >= 4) {
                ProjectBF16Tile<4>(src, weight, dst, k, n, input_stride, w_stride, width);
                i += 4;
            } else if (left >= 2) {
                ProjectBF16Tile<2>(src, weight, dst, k, n, input_stride, w_stride, width);
                i += 2;
            } else {
                ProjectBF16Tile<1>(src, weight, dst, k, n, input_stride, w_stride, width);
                ++i;
            }
        }
        j += width;
    }
}

#ifdef MINI_INFER_X86_BF16
struct ProjectionBlocking {
    int rows;
    int column_parts;
    int tile_columns;
};

// 每个任务独立算完 K。L1 尽量保留一个微块的输入和多列权重，L2 容纳整个行块。
// 缓存不足时仍可流式读取一个微块。按完整微块分工，只有最后一份可能有尾列。
ProjectionBlocking ChooseProjectionBlocking(int m, int k, int n, int threads, std::size_t output_bytes,
                                            cpu::CpuCache cache) {
    constexpr int tile = kBF16Tile;
    const auto row_bytes = k * sizeof(BFloat16);
    const auto fitting = [&](std::size_t capacity, int fixed, int limit) {
        const auto reserved = fixed * row_bytes;
        if (capacity <= reserved) return tile;
        const auto count = (capacity - reserved) / (row_bytes + fixed * output_bytes);
        if (count >= static_cast<std::size_t>(limit)) return limit;
        const int aligned = static_cast<int>(count) / tile * tile;
        return std::max(tile, aligned);
    };

    const int column_groups = 1 + (n - 1) / tile;
    const int parts = std::min(threads, column_groups);
    const int groups_per_part = 1 + (column_groups - 1) / parts;
    const int columns = fitting(cache.l1_data_bytes, tile, n);
    const int panel = tile * std::min(columns / tile, groups_per_part);

    // 同时满足 L2 容量和并行度，均分完整行组，避免最后一块过小。
    const int capacity = fitting(cache.l2_bytes, panel, m);
    const int row_parts = std::max(1 + (m - 1) / capacity, 1 + (threads - 1) / parts);
    if (row_parts == 1) return {m, parts, panel};
    const int row_groups = 1 + (m - 1) / tile;
    return {tile * (1 + (row_groups - 1) / row_parts), parts, panel};
}
#endif

// X[M,K] @ W[N,K].T：按输出列或完整行组分工，线程独立算完每个点积。
template <typename Out>
void ProjectBF16Rows(const BFloat16* x, const BFloat16* w, Out* output,
                     int m, int k, int n, std::size_t x_stride, std::size_t w_stride, bool native) {
#ifdef MINI_INFER_X86_BF16
    const auto cache = native && m >= kBF16Tile && n >= kBF16Tile ? cpu::GetCpuCache() : cpu::CpuCache{};
    if (cache.l1_data_bytes && cache.l2_bytes) {
        const auto work = static_cast<std::size_t>(m) * n * k;
        const int threads = cpu::ParallelThreads(work, cpu::kMinParallelMultiplyAdds);
        const auto blocking = ChooseProjectionBlocking(m, k, n, threads, sizeof(Out), cache);
        const int groups = 1 + (n - 1) / kBF16Tile;
        const int per_part = groups / blocking.column_parts;
        const int extra = groups % blocking.column_parts;
        const std::int64_t row_blocks = 1 + (m - 1) / blocking.rows;
        // 列分区数等于线程数时，每个线程跨行块复用同一段权重。
#if defined(_OPENMP) && __has_include(<omp.h>)
#pragma omp parallel for collapse(2) schedule(static, 1) num_threads(threads) if (threads > 1)
#endif
        for (std::int64_t i = 0; i < row_blocks; ++i) {
            for (int part = 0; part < blocking.column_parts; ++part) {
                const int row = static_cast<int>(i) * blocking.rows;
                const int col = (part * per_part + std::min(part, extra)) * kBF16Tile;
                const int width = part + 1 == blocking.column_parts ? n - col : (per_part + (part < extra)) * kBF16Tile;
                ProjectBF16Block(x + row * x_stride, w + col * w_stride,
                                 output + static_cast<std::size_t>(row) * n + col,
                                 std::min(blocking.rows, m - row), width, k, n, x_stride, w_stride, blocking.tile_columns);
            }
        }
        return;
    }
#endif
    const int rows = std::min(m, 128);
    const auto input_stride = ProjectionStride(k);
    const auto elements = rows * input_stride;
    const auto capacity = elements + kVectorFloats - 1;
    std::unique_ptr<float[]> storage;
    float* input = nullptr;
    if (!native) {
        storage.reset(new float[capacity]);
        void* start = storage.get();
        auto bytes = capacity * sizeof(float);
        input = static_cast<float*>(std::align(kVectorFloats * sizeof(float), elements * sizeof(float), start, bytes));
    }
    for (int first = 0; first < m;) {
        const int count = std::min(rows, m - first);
        if (!native) {
            for (int i = 0; i < count; ++i) {
                const auto* row = x + (first + i) * x_stride;
                std::transform(row, row + k, input + i * input_stride, cpu::Load<BFloat16>);
            }
        }
        const auto work = static_cast<std::size_t>(count) * n * k;
        const int threads = cpu::ParallelThreads(work, cpu::kMinParallelMultiplyAdds);
        // 窄输出沿 M 切，保留原有 8/4/2/1 行分组及其 K 维累加顺序。
        const int row_groups = (count + 7) / 8;
        const bool split_rows = row_groups > n;
        const int units = split_rows ? row_groups : n;
        // 小投影静态均分；大投影给每个线程多份任务，减少快核等慢核的时间。
        constexpr int parts_per_thread = 4;
        constexpr std::size_t min_work_per_part = 256 * 1024;
        const bool use_dynamic_schedule = threads > 1 && !split_rows && units / threads >= parts_per_thread &&
                                          work / threads >= parts_per_thread * min_work_per_part;
        const int parts = use_dynamic_schedule ? threads * parts_per_thread : std::min(units, threads);
        const int per_part = units / parts;
        const int extra = units % parts;
        const auto project = [&](int part) {
            const int begin = part * per_part + std::min(part, extra);
            const int length = per_part + (part < extra);
            const int row = split_rows ? begin * 8 : 0;
            const int col = split_rows ? 0 : begin;
            const int height = split_rows ? std::min(count - row, length * 8) : count;
            const int width = split_rows ? n : length;
            const auto* weight = w + col * w_stride;
            auto* dst = output + static_cast<std::size_t>(first + row) * n + col;
#ifdef MINI_INFER_X86_BF16
            if (native) {
                return ProjectBF16Block(x + (first + row) * x_stride, weight, dst, height, width, k, n, x_stride, w_stride);
            }
#endif
            ProjectBF16Block(input + row * input_stride, weight, dst, height, width, k, n, input_stride, w_stride);
        };
        if (parts == 1) {
            project(0);
        } else if (use_dynamic_schedule) {
#if defined(_OPENMP) && __has_include(<omp.h>)
#pragma omp parallel for schedule(dynamic) num_threads(threads)
#endif
            for (int part = 0; part < parts; ++part) project(part);
        } else {
#if defined(_OPENMP) && __has_include(<omp.h>)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
            for (int part = 0; part < parts; ++part) project(part);
        }
        first += count;
    }
}

template <typename Out>
void MatmulBF16Rows(const BFloat16* x, const BFloat16* w, Out* output,
                    int m, int k, int n, std::size_t x_stride, std::size_t w_stride) {
#ifdef MINI_INFER_X86_BF16
    if (k % kBF16Vector == 0 && cpu::HasAVX512BF16()) {
        int row = FirstTinyBF16Row(x, m, k, x_stride);
        // 保留原行块的归约分组，只用 AVX2 重算含极小值的行。单行回退时跳过原生点积。
        if (m > 1 || row == m) {
            ProjectBF16Rows(x, w, output, m, k, n, x_stride, w_stride, /*native=*/true);
        }
        while (row < m) {
            ProjectBF16Rows(x + row * x_stride, w, output + static_cast<std::size_t>(row) * n,
                            1, k, n, x_stride, w_stride, /*native=*/false);
            if (++row == m) break;
            row += FirstTinyBF16Row(x + row * x_stride, m - row, k, x_stride);
        }
        return;
    }
#endif
    ProjectBF16Rows(x, w, output, m, k, n, x_stride, w_stride, /*native=*/false);
}
#endif

#ifdef MINI_INFER_X86_BF16
// 非按行投影的通用布局仍按整个矩阵决定是否回退。
bool HasTinyBF16(const BFloat16* data, int rows, int cols, StrideView stride) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const auto bits = data[i * stride[0] + j * stride[1]].bits & 0x7fffu;
            if (bits != 0 && bits < kTinyBF16) return true;
        }
    }
    return false;
}

// BF16 重载用 VDPBF16PS 同时更新 16 个 FP32 累加器，每个累加器对应一列。
// 指令先算高半字，再算低半字，因此把 K 维的第 p 项放在高位，第 p+1 项放在低位。缺少末项时补零。
template <typename Out>
__attribute__((target("avx512f,avx512bf16"))) void MatmulAVX512(const BFloat16* a, const BFloat16* b, Out* output,
                                                                std::size_t m, std::size_t k, std::size_t n, StrideView as, StrideView bs) {
    std::vector<std::uint32_t> pairs((k + 1) / 2 * 16);
    for (std::size_t j = 0; j < n; j += 16) {
        const auto width = std::min<std::size_t>(16, n - j);
        for (std::size_t p = 0; p < k; p += 2) {
            for (std::size_t lane = 0; lane < width; ++lane) {
                const auto* rhs = b + p * bs[0] + (j + lane) * bs[1];
                pairs[p / 2 * 16 + lane] = (std::uint32_t{rhs[0].bits} << 16) | (p + 1 < k ? rhs[bs[0]].bits : 0);
            }
        }
        for (std::size_t i = 0; i < m; ++i) {
            __m512 sum = _mm512_setzero_ps();
            for (std::size_t p = 0; p < k; p += 2) {
                const auto* lhs = a + i * as[0] + p * as[1];
                const auto pair = (std::uint32_t{lhs[0].bits} << 16) | (p + 1 < k ? lhs[as[1]].bits : 0);
                const auto x = _mm512_set1_epi32(static_cast<int>(pair));
                const auto y = _mm512_loadu_si512(pairs.data() + p / 2 * 16);
                sum = _mm512_dpbf16_ps(sum, reinterpret_cast<__m512bh>(x), reinterpret_cast<__m512bh>(y));
            }
            auto* dst = output + i * n + j;
            if constexpr (std::is_same_v<Out, float>) {
                _mm512_mask_storeu_ps(dst, static_cast<__mmask16>((1u << width) - 1), sum);
            } else {
                float values[16];
                _mm512_storeu_ps(values, sum);
                std::transform(values, values + width, dst, cpu::Store<Out>);
            }
        }
    }
}
#endif

// 输入类型决定计算路径，输出类型只决定写回精度。
// MatmulFloat<Float16>
//   ├─ AVX-512F     → MatmulAVX512（16 列）
//   ├─ AVX + F16C   → MatmulF16C（8 列）
//   └─ 其余情况     → 标量计算
// MatmulFloat<BFloat16>
//   ├─ 适合按行投影且支持 AVX2 → MatmulBF16Rows，可按线程预算并行
//   ├─ 其余布局通过极小值检查且支持 AVX-512 BF16 → MatmulAVX512
//   └─ 其余情况     → 标量计算
template <typename T, typename Out>
void MatmulFloat(const void* a, const void* b, Out* result, int m, int k, int n,
                 StrideView a_stride, StrideView b_stride) {
    const auto* lhs = static_cast<const T*>(a);
    const auto* rhs = static_cast<const T*>(b);

#ifdef MINI_INFER_X86_F16C
    if constexpr (std::is_same_v<T, Float16>) {
        if (cpu::HasAVX512F()) return MatmulAVX512(lhs, rhs, result, m, k, n, a_stride, b_stride);
        if (cpu::HasF16C()) return MatmulF16C(lhs, rhs, result, m, k, n, a_stride, b_stride);
    }
#endif
#ifdef MINI_INFER_X86_AVX2
    if constexpr (std::is_same_v<T, BFloat16>) {
        const bool by_rows = k >= 8 && a_stride[1] == 1 && b_stride[0] == 1 &&
                             b_stride[1] >= static_cast<std::size_t>(k) && cpu::HasAVX2();
#ifdef MINI_INFER_X86_BF16
        if (!by_rows && cpu::HasAVX512BF16() &&
            !HasTinyBF16(lhs, m, k, a_stride) && !HasTinyBF16(rhs, k, n, b_stride)) {
            return MatmulAVX512(lhs, rhs, result, m, k, n, a_stride, b_stride);
        }
#endif
        if (by_rows) return MatmulBF16Rows(lhs, rhs, result, m, k, n, a_stride[0], b_stride[1]);
    }
#endif

    // FP32 输出直接用目标行累加；半精度输出只需一行临时空间。
    std::vector<float> scratch;
    if constexpr (!std::is_same_v<Out, float>) scratch.resize(n);
    for (int i = 0; i < m; ++i) {
        auto* output_row = result + static_cast<std::size_t>(i) * n;
        auto* row = scratch.data();
        if constexpr (std::is_same_v<Out, float>) row = output_row;
        std::fill_n(row, n, 0.0f);
        for (int p = 0; p < k; ++p) {
            const float a_value = cpu::Load(lhs[i * a_stride[0] + p * a_stride[1]]);
            const auto* b_row = rhs + p * b_stride[0];
            for (int j = 0; j < n; ++j) {
                row[j] += a_value * cpu::Load(b_row[j * b_stride[1]]);
            }
        }
        if constexpr (!std::is_same_v<Out, float>) {
            std::transform(row, row + n, output_row, cpu::Store<Out>);
        }
    }
}

}  // namespace

void MatmulCPU(const Tensor& activation, const Tensor& rhs, Tensor& result) {
    const int m = activation.size(0), k = activation.size(1), n = rhs.size(1);
    if (m == 0 || n == 0) return;

    const Tensor lhs = MatmulInput(activation, rhs.dtype());
    const auto* a = lhs.data_ptr();
    const auto* b = rhs.data_ptr();
    auto* output = result.data_ptr();
    const auto a_stride = lhs.stride(), b_stride = rhs.stride();
    const auto floating = [&](auto* out) {
        switch (rhs.dtype()) {
        case Dtype::kFloat32:
            return MatmulFloat<float>(a, b, out, m, k, n, a_stride, b_stride);
        case Dtype::kFloat16:
            return MatmulFloat<Float16>(a, b, out, m, k, n, a_stride, b_stride);
        case Dtype::kBFloat16:
            return MatmulFloat<BFloat16>(a, b, out, m, k, n, a_stride, b_stride);
        default:
            throw std::invalid_argument("MatmulCPU: unsupported input dtype");
        }
    };

    switch (result.dtype()) {
    case Dtype::kFloat32:
        return floating(static_cast<float*>(output));
    case Dtype::kFloat16:
        return floating(static_cast<Float16*>(output));
    case Dtype::kBFloat16:
        return floating(static_cast<BFloat16*>(output));
    case Dtype::kInt8:
    case Dtype::kUInt8:
        MatmulInteger<std::uint8_t>(a, b, output, m, k, n, a_stride, b_stride);
        return;
    case Dtype::kInt16:
        MatmulInteger<std::uint16_t>(a, b, output, m, k, n, a_stride, b_stride);
        return;
    case Dtype::kInt32:
        MatmulInteger<std::uint32_t>(a, b, output, m, k, n, a_stride, b_stride);
        return;
    case Dtype::kInt64:
        MatmulInteger<std::uint64_t>(a, b, output, m, k, n, a_stride, b_stride);
        return;
    default:
        throw std::invalid_argument("MatmulCPU: unsupported dtype");
    }
}

void MatmulBackwardCPU(const Tensor& a, const Tensor& b, const Tensor& grad,
                       Tensor& da, Tensor& db) {
    matmul_out(grad, b.transpose(0, 1), da);
    matmul_out(a.transpose(0, 1), grad, db);
}

}  // namespace mtensor
