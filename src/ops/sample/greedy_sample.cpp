#include <limits>
#include <stdexcept>

#include "mini_infer/ops/sample.h"
#include "core/profiler/profiler.h"
#include "backend/dispatch.h"
#include "ops/common/input_checks.h"

namespace mtensor {

Tensor greedy_sample(const Tensor& logits, const std::vector<std::int32_t>& sample_rows) {
    profile::Scope trace(profile::Tag::GreedySample);
    CheckFloatMatrix(logits, "greedy_sample expects nonempty FP32 logits [batch, vocab]");
    if (sample_rows.empty() || sample_rows.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("greedy_sample requires between 1 and INT_MAX rows");
    }
    for (const auto row : sample_rows) {
        if (row < 0 || row >= logits.size(0)) throw std::out_of_range("greedy_sample row out of range");
    }
    const int count = static_cast<int>(sample_rows.size());
    const Tensor rows(sample_rows.data(), {count}, Dtype::kInt32, logits.device());
    Tensor token_ids({count}, Dtype::kInt32, logits.device());
    GetKernelTable().greedy_sample.call(logits.device(), "greedy_sample", logits, rows, token_ids);
    return token_ids;
}

} // namespace mtensor
