#include <cstdint>

#include "mini_infer/ops/sample.h"
#include "backend/dispatch.h"

namespace mtensor {

void GreedySampleCPU(DeviceContext&, const Tensor& logits, const Tensor& rows, Tensor& token_ids) {
    const auto* scores = static_cast<const float*>(logits.data_ptr());
    const auto* sample_rows = static_cast<const std::int32_t*>(rows.data_ptr());
    auto* ids = static_cast<std::int32_t*>(token_ids.data_ptr());
    const auto token_stride = logits.stride()[1];
    const int vocab_size = logits.size(1);
    for (int i = 0; i < rows.size(0); ++i) {
        const auto* row_scores = scores + sample_rows[i] * logits.stride()[0];
        int best = 0;
        for (int token = 1; token < vocab_size; ++token) {
            if (row_scores[token * token_stride] > row_scores[best * token_stride]) best = token;
        }
        ids[i] = best;
    }
}

} // namespace mtensor
