#include <cstdint>
#include <cstring>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"
#include "backend/common/dtype_dispatch.h"

namespace mtensor {

void EmbeddingCPU(const Tensor& weight, const Tensor& indices, Tensor& output) {
    const auto* ids = static_cast<const std::int32_t*>(indices.data_ptr());
    const auto* values = static_cast<const std::byte*>(weight.data_ptr());
    auto* result = static_cast<std::byte*>(output.data_ptr());
    const auto row_bytes = weight.size(1) * dtype_size(weight.dtype());
    for (int row = 0; row < indices.size(0); ++row) {
        std::memcpy(result + row * row_bytes, values + ids[row] * row_bytes, row_bytes);
    }
}

void EmbeddingGradCPU(const Tensor& grad, const Tensor& indices, Tensor& weight_grad) {
    const auto* ids = static_cast<const std::int32_t*>(indices.data_ptr());
    const int width = weight_grad.size(1);
    std::vector<int> first(weight_grad.size(0), -1), next(indices.size(0));
    for (int row = indices.size(0) - 1; row >= 0; --row) {
        next[row] = first[ids[row]];
        first[ids[row]] = row;
    }
    DispatchFloatingDtypes(grad.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* source = static_cast<const T*>(grad.data_ptr());
        auto* result = static_cast<T*>(weight_grad.data_ptr());
        for (int id = 0; id < weight_grad.size(0); ++id) {
            if (first[id] < 0) continue;
            for (int col = 0; col < width; ++col) {
                float sum = 0;
                for (int row = first[id]; row >= 0; row = next[row]) {
                    sum += static_cast<float>(source[static_cast<std::size_t>(row) * width + col]);
                }
                result[static_cast<std::size_t>(id) * width + col] = static_cast<T>(sum);
            }
        }
    });
}

}  // namespace mtensor
