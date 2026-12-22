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

template <typename T>
void RotateHeads(const T* input, T* output, int width, const RoPEParams& params, const float* angles) {
    const int pairs_per_head = params.head_width / 2;
    const int pair_stride = params.interleaved ? 2 : 1;
    const int partner_offset = params.interleaved ? 1 : pairs_per_head;
    for (int head = 0; head < width; head += params.head_width) {
        for (int pair = 0; pair < pairs_per_head; ++pair) {
            const float cosine = angles[2 * pair];
            const float sine = params.inverse ? -angles[2 * pair + 1] : angles[2 * pair + 1];
            const int i = head + pair_stride * pair;
            const float first = static_cast<float>(input[i]);
            const float second = static_cast<float>(input[i + partner_offset]);
            output[i] = static_cast<T>(first * cosine - second * sine);
            output[i + partner_offset] = static_cast<T>(first * sine + second * cosine);
        }
    }
}

}  // namespace

void RoPECPU(DeviceContext&, const Tensor& q, const Tensor* k, const Tensor& position_ids,
             const RoPEParams& params, Tensor& q_out, Tensor* k_out) {
    static thread_local RoPECache cache;
    const int head_width = params.head_width;
    const float base = params.base;
    if (!cache.matches(head_width, base)) {
        cache = {base, BuildRoPETable(head_width, base)};
    }

    const auto* angles = static_cast<const float*>(cache.table.data_ptr());
    const int cached_rows = cache.table.empty() ? 0 : cache.table.size(0);
    const auto* positions = static_cast<const std::int32_t*>(position_ids.data_ptr());
    const int rows = q.size(0);
    const int q_width = q.size(1);
    const int k_width = k ? k->size(1) : 0;

    DispatchFloatingDtypes(q.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const auto* query = static_cast<const T*>(q.data_ptr());
        const auto* key = k ? static_cast<const T*>(k->data_ptr()) : nullptr;
        auto* query_out = static_cast<T*>(q_out.data_ptr());
        auto* key_out = k_out ? static_cast<T*>(k_out->data_ptr()) : nullptr;

        const auto rotate_row = [&](std::size_t row, std::vector<float>& scratch) {
            const std::int64_t pos = positions ? positions[row] : static_cast<std::int64_t>(row) + params.pos_offset;
            const float* rotation;
            if (pos >= 0 && pos < cached_rows) {
                rotation = angles + pos * head_width;
            } else {
                // 表外位置只算一次，Q/K 的所有头共用这一行。
                scratch.resize(head_width);
                for (int pair = 0; pair < head_width / 2; ++pair) {
                    const float exponent = -static_cast<float>(2 * pair) / head_width;
                    const float angle = static_cast<float>(pos) * std::pow(base, exponent);
                    scratch[2 * pair] = std::cos(angle);
                    scratch[2 * pair + 1] = std::sin(angle);
                }
                rotation = scratch.data();
            }
            RotateHeads(query + row * q_width, query_out + row * q_width, q_width, params, rotation);
            if (key) RotateHeads(key + row * k_width, key_out + row * k_width, k_width, params, rotation);
        };

        std::vector<float> scratch;
#if defined(_OPENMP) && __has_include(<omp.h>)
        const int threads = std::min({rows, 8, omp_get_max_threads()});
        const auto elements = q.numel() + (k ? k->numel() : 0);
        if (elements >= 8192 && threads > 1) {
#pragma omp parallel for schedule(static) num_threads(threads) private(scratch)
            for (int row = 0; row < rows; ++row) rotate_row(row, scratch);
            return;
        }
#endif
        for (int row = 0; row < rows; ++row) rotate_row(row, scratch);
    });
}

}  // namespace mtensor
