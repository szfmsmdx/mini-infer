#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "mini_infer/ops/position_embedding.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/common/rope_cache.h"
#include "backend/dispatch.h"

namespace mtensor {
namespace {

Tensor BuildRoPETable(int head_width, float base) {
    const int rows = RoPECache::capacity(head_width);
    if (rows == 0) return {};

    Tensor table({rows, head_width}, Dtype::kFloat32, Device::kCPU);
    auto* angles = static_cast<float*>(table.data_ptr());
    const int pairs_per_head = head_width / 2;
    std::vector<float> frequencies(pairs_per_head);
    for (int pair = 0; pair < pairs_per_head; ++pair) {
        frequencies[pair] = std::pow(base, -static_cast<float>(2 * pair) / head_width);
    }
#if defined(_OPENMP) && __has_include(<omp.h>)
    const int threads = std::min(8, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int pos = 0; pos < rows; ++pos) {
        for (int pair = 0; pair < pairs_per_head; ++pair) {
            const float angle = pos * frequencies[pair];
            const int index = pos * head_width + 2 * pair;
            angles[index] = std::cos(angle);
            angles[index + 1] = std::sin(angle);
        }
    }
    return table;
}

}  // namespace

void RoPECPU(DeviceContext&, const Tensor& x, int head_width, float base, bool inverse,
             int pos_offset, const Tensor& position_ids, bool interleaved, Tensor& output) {
    static thread_local RoPECache cache;
    if (!cache.matches(head_width, base)) {
        cache = {base, BuildRoPETable(head_width, base)};
    }

    const auto* angles = static_cast<const float*>(cache.table.data_ptr());
    const int cached_rows = cache.table.empty() ? 0 : cache.table.size(0);
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    const int rows = x.size(0);
    const int width = x.size(1);
    const int pairs_per_head = head_width / 2;
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* input = static_cast<const T*>(x.data_ptr());
        auto* result = static_cast<T*>(output.data_ptr());

        const auto rotate_row = [&](std::size_t row) {
            const std::int64_t pos = positions ? positions[row] : static_cast<std::int64_t>(row) + pos_offset;
            const auto* cached = pos >= 0 && pos < cached_rows ? angles + pos * head_width : nullptr;
            // 同一 token 各头的相同通道对共用角度。
            for (int pair = 0; pair < pairs_per_head; ++pair) {
                float cosine, sine;
                if (cached) {
                    cosine = cached[2 * pair];
                    sine = cached[2 * pair + 1];
                } else {
                    const float angle = static_cast<float>(pos) * std::pow(base, -static_cast<float>(2 * pair) / head_width);
                    cosine = std::cos(angle);
                    sine = std::sin(angle);
                }
                if (inverse) sine = -sine;
                const auto offset = row * width + (interleaved ? 2 * pair : pair);
                for (int head_col = 0; head_col < width; head_col += head_width) {
                    const auto index = offset + head_col;
                    const auto other = index + (interleaved ? 1 : pairs_per_head);
                    const float first = static_cast<float>(input[index]);
                    const float second = static_cast<float>(input[other]);
                    result[index] = static_cast<T>(first * cosine - second * sine);
                    result[other] = static_cast<T>(first * sine + second * cosine);
                }
            }
        };
#if defined(_OPENMP) && __has_include(<omp.h>)
        const int threads = std::min({rows, 8, omp_get_max_threads()});
        if (x.numel() >= 8192 && threads > 1) {
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int row = 0; row < rows; ++row) rotate_row(row);
            return;
        }
#endif
        for (int row = 0; row < rows; ++row) rotate_row(row);
    });
}

}  // namespace mtensor
