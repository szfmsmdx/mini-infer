#include <cmath>
#include <cstddef>

#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"

namespace mtensor {

void RoPECPU(const Tensor& x, int head_width, float base, bool inverse,
             int pos_offset, bool interleaved, Tensor& output) {
    const int rows = x.size(0);
    const int width = x.size(1);
    const int pairs_per_head = head_width / 2;
    DispatchFloatingDtypes(x.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* input = static_cast<const T*>(x.data_ptr());
        auto* result = static_cast<T*>(output.data_ptr());

        for (int row = 0; row < rows; ++row) {
            const float position = static_cast<float>(
                static_cast<std::size_t>(pos_offset) + static_cast<std::size_t>(row));
            for (int head_col = 0; head_col < width; head_col += head_width) {
                for (int pair = 0; pair < pairs_per_head; ++pair) {
                    const float exponent = -static_cast<float>(2 * pair) / head_width;
                    const float angle = position * std::pow(base, exponent);
                    const float cosine = std::cos(angle);
                    const float sine = inverse ? -std::sin(angle) : std::sin(angle);
                    const std::size_t index = static_cast<std::size_t>(row) * width +
                                              head_col + (interleaved ? 2 * pair : pair);
                    const auto other = index + (interleaved ? 1 : pairs_per_head);
                    const float first = static_cast<float>(input[index]);
                    const float second = static_cast<float>(input[other]);
                    result[index] = static_cast<T>(first * cosine - second * sine);
                    result[other] = static_cast<T>(first * sine + second * cosine);
                }
            }
        }
    });
}

}  // namespace mtensor
