#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>

#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/cpu/half_math.h"
#include "core/runtime/parallel.h"
#include "backend/dispatch.h"

namespace mtensor {
namespace {

float ExpScores(float* scores, std::size_t visible, float maximum) {
    float denominator = 0.0f;
    for (std::size_t pos = 0; pos < visible; ++pos) {
        scores[pos] = std::exp(scores[pos] - maximum);
        denominator += scores[pos];
    }
    return denominator;
}

#ifdef MINI_INFER_X86_AVX2
#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
inline __m256
LoadKV8(const float* data) {
    return _mm256_loadu_ps(data);
}

#ifndef _MSC_VER
__attribute__((target("avx2")))
#endif
inline __m256
LoadKV8(const BFloat16* data) {
    return cpu::WidenBF16x8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data)));
}

#ifndef _MSC_VER
__attribute__((target("avx2,f16c")))
#endif
inline __m256
LoadKV8(const Float16* data) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data)));
}

// D64 的一个 Q 头正好放进 8 个 AVX2 向量。按页扫描 KV，页内按固定行距前进。
template <typename CacheT, typename T>
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
void
PagedHead64AVX2(const T* query, void* const* pages, std::size_t page_offset,
                std::size_t block_size, std::size_t kv_channels, std::size_t visible,
                float scale, float* scores, T* output) {
    float x[64];
    std::transform(query, query + 64, x, cpu::Load<T>);
    float maximum = -std::numeric_limits<float>::infinity();
    for (std::size_t first = 0, page = 0; first < visible; first += block_size, ++page) {
        const auto* keys = static_cast<const CacheT*>(pages[page]) + page_offset;
        const auto count = std::min(block_size, visible - first);
        for (std::size_t i = 0; i < count; ++i) {
            const auto* key = keys + i * kv_channels;
            __m256 sums[4];
            for (int col = 0; col < 32; col += 8) {
                const auto lo = _mm256_mul_ps(_mm256_loadu_ps(x + col), LoadKV8(key + col));
                const auto hi = _mm256_mul_ps(_mm256_loadu_ps(x + col + 32), LoadKV8(key + col + 32));
                sums[col / 8] = _mm256_add_ps(lo, hi);
            }
            const auto sum = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
            auto halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
            float dot = _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
            // 分组求和可能在正负项抵消前溢出，按原顺序重算。
            if (!std::isfinite(dot)) {
                dot = 0.0f;
                for (int col = 0; col < 64; ++col) dot += x[col] * cpu::Load(key[col]);
            }
            scores[first + i] = dot * scale;
            maximum = std::max(maximum, scores[first + i]);
        }
    }

    // 沿头宽并行，保留每个通道按 token 顺序累加的 FP32 结果。
    const float denominator = ExpScores(scores, visible, maximum);
    __m256 acc[8] = {};
    for (std::size_t first = 0, page = 0; first < visible; first += block_size, ++page) {
        const auto* values = static_cast<const CacheT*>(pages[page]) + page_offset + block_size * kv_channels;
        const auto count = std::min(block_size, visible - first);
        for (std::size_t i = 0; i < count; ++i) {
            const auto weight = _mm256_set1_ps(scores[first + i] / denominator);
            const auto* value = values + i * kv_channels;
            for (int j = 0; j < 8; ++j) {
                acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(weight, LoadKV8(value + j * 8)));
            }
        }
    }
    for (int j = 0; j < 8; ++j) _mm256_storeu_ps(x + j * 8, acc[j]);
    std::transform(x, x + 64, output, cpu::Store<T>);
}
#endif

} // namespace

void PagedCausalAttentionCPU(DeviceContext&, const Tensor& q, const Tensor& k, const Tensor& v, int heads,
                             const PagedAttentionParams& params, Tensor& output) {
    const auto block_size = params.block_size;
    const auto layer_offset = params.layer_offset;
    const auto* positions = params.position_ids;
    const int tokens = q.size(0);
    const auto channels = static_cast<std::size_t>(q.size(1));
    const auto head_width = channels / heads;
    const auto kv_channels = static_cast<std::size_t>(k.size(1));
    const auto group_size = channels / kv_channels;
    const auto value_offset = block_size * kv_channels;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    auto* result = output.data_ptr();

    const auto jobs = static_cast<std::ptrdiff_t>(tokens) * heads;
    int threads = 1;
#if defined(_OPENMP) && __has_include(<omp.h>)
    // 按实际可见的 QK 点积估算工作量，短上下文的小批 decode 直接串行。
    std::size_t pairs = 0;
    for (int i = 0; i < tokens; ++i) pairs += positions[i] + 1;
    if (jobs > 1) threads = cpu::ParallelThreads(pairs * channels, cpu::kMinParallelMultiplyAdds);
#endif
    // 相邻线程的分数行留出一个缓存行，避免行尾和下一行的开头反复互相失效。
    constexpr int padding = 64 / sizeof(float);
    int score_stride = params.max_kv_len;
    if (threads > 1 && score_stride <= std::numeric_limits<int>::max() - padding) score_stride += padding;
    const int score_row_count = static_cast<int>(std::min<std::ptrdiff_t>(jobs, threads));
    Tensor score_rows({score_row_count, score_stride}, Dtype::kFloat32, Device::kCPU);
    auto* scratch = static_cast<float*>(score_rows.data_ptr());
    if (params.profile) {
        std::memset(result, 0, output.nbytes());
        return;
    }

    DispatchAttentionDtypes(q.dtype(), params.kv_cache_dtype, [&](auto input_tag, auto cache_tag) {
        using T = typename decltype(input_tag)::type;
        using CacheT = typename decltype(cache_tag)::type;
        const auto* queries = static_cast<const T*>(q.data_ptr());
        const auto* keys = static_cast<const T*>(k.data_ptr());
        const auto* values = static_cast<const T*>(v.data_ptr());

        const auto key_at = [&](std::size_t block_start, std::size_t pos) {
            auto* page = static_cast<CacheT*>(params.blocks[block_start + pos / block_size]);
            return page + layer_offset + (pos % block_size) * kv_channels;
        };

        const auto write_kv = [&](std::size_t i) {
            auto* key = key_at(params.block_starts[i], positions[i]);
            const auto src = i * kv_channels;
            if constexpr (std::is_same_v<T, CacheT>) {
                std::copy_n(keys + src, kv_channels, key);
                std::copy_n(values + src, kv_channels, key + value_offset);
            } else {
                std::transform(keys + src, keys + src + kv_channels, key, cpu::Load<T>);
                std::transform(values + src, values + src + kv_channels, key + value_offset, cpu::Load<T>);
            }
        };

#ifdef MINI_INFER_X86_AVX2
        const bool avx2 = head_width == 64 && cpu::HasAVX2() &&
                          (!std::is_same_v<CacheT, Float16> || cpu::HasF16C());
#endif
        const auto attend = [&](std::ptrdiff_t job, float* scores) {
            const auto row = job / heads;
            const auto block_start = params.block_starts[row];
            const std::size_t visible = positions[row] + 1;
            const auto offset = job * head_width;
            const auto kv_offset = (job % heads / group_size) * head_width;
            const auto* query = queries + offset;
#ifdef MINI_INFER_X86_AVX2
            if (avx2) {
                PagedHead64AVX2<CacheT>(query, params.blocks + block_start, layer_offset + kv_offset, block_size,
                                        kv_channels, visible, scale, scores, static_cast<T*>(result) + offset);
                return;
            }
#endif
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t pos = 0; pos < visible; ++pos) {
                const auto* key = key_at(block_start, pos) + kv_offset;
                float dot = 0.0f;
                for (std::size_t col = 0; col < head_width; ++col) dot += cpu::Load(query[col]) * cpu::Load(key[col]);
                scores[pos] = dot * scale;
                maximum = std::max(maximum, scores[pos]);
            }

            const float denominator = ExpScores(scores, visible, maximum);
            // D64 在所有 CPU 上都直接写回输入类型，其他头宽仍由算子入口转换。
            float local[64];
            auto* out = head_width == 64 ? local : static_cast<float*>(result) + offset;
            std::fill_n(out, head_width, 0.0f);
            for (std::size_t pos = 0; pos < visible; ++pos) {
                const auto* value = key_at(block_start, pos) + value_offset + kv_offset;
                const float weight = scores[pos] / denominator;
                for (std::size_t col = 0; col < head_width; ++col) out[col] += weight * cpu::Load(value[col]);
            }
            if (head_width == 64) std::transform(local, local + 64, static_cast<T*>(result) + offset, cpu::Store<T>);
        };
#if defined(_OPENMP) && __has_include(<omp.h>)
        if (threads > 1) {
            if (jobs <= threads) {
                // 每个头独占一行。先写少量 KV，省去线程间同步和动态领取任务。
                for (int i = 0; i < tokens; ++i) write_kv(i);
#pragma omp parallel for schedule(static) num_threads(threads)
                for (std::ptrdiff_t job = 0; job < jobs; ++job) attend(job, scratch + job * score_stride);
                return;
            }
            // 长短请求混排时动态分配整行；行数较少时拆到单个 Q 头。
            const int chunk = tokens >= 2 * threads ? heads : 1;
#pragma omp parallel num_threads(threads)
            {
                // 每个 token 唯一写入自己的 KV。隐式屏障保证后续请求能读到同批刚写满的共享页。
#pragma omp for schedule(static)
                for (int i = 0; i < tokens; ++i) write_kv(i);
                auto* scores = scratch + static_cast<std::size_t>(omp_get_thread_num()) * score_stride;
#pragma omp for schedule(dynamic, chunk)
                for (std::ptrdiff_t job = 0; job < jobs; ++job) attend(job, scores);
            }
            return;
        }
#endif
        for (int i = 0; i < tokens; ++i) write_kv(i);
        for (std::ptrdiff_t job = 0; job < jobs; ++job) attend(job, scratch);
    });
}

} // namespace mtensor
