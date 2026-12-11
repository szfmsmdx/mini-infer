#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

struct ModelOutputItem {
    std::size_t req_id; // 取自对应的 ModelInputItem。
    Tensor logits;
    std::optional<std::int32_t> sample_token;
    bool is_eos = false; // 保留实际采样 ID，由 Scheduler 判停并过滤 EOS。
};

struct ModelOutput {
    std::vector<ModelOutputItem> batches;
};

} // namespace mtensor
