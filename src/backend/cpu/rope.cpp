#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined(_OPENMP) && __has_include(<omp.h>)
#include <omp.h>
#endif

#include "mini_infer/ops/position_embedding.h"
#include "backend/common/dtype_dispatch.h"
#include "backend/dispatch.h"

namespace mtensor {

void RoPECPU(DeviceContext&, const Tensor& x, int head_width, float base, bool inverse,
             int pos_offset, const Tensor& position_ids, bool interleaved, Tensor& output) {
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    const int rows = x.size(0);
    const int width = x.size(1);
    const int pairs_per_head = head_width / 2;
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* input = static_cast<const T*>(x.data_ptr());
        auto* result = static_cast<T*>(output.data_ptr());

        const auto rotate_row = [&](std::size_t row) {
            const float position = positions ? static_cast<float>(positions[row]) : static_cast<float>(pos_offset + row);
            // 同一 token 各头的相同通道对共用角度。
            for (int pair = 0; pair < pairs_per_head; ++pair) {
                const float exponent = -static_cast<float>(2 * pair) / head_width;
                const float angle = position * std::pow(base, exponent);
                const float cosine = std::cos(angle);
                const float sine = inverse ? -std::sin(angle) : std::sin(angle);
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
