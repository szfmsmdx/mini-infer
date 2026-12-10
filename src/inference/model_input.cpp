#include <limits>
#include <stdexcept>
#include <utility>

#include "mini_infer/inference/model_input.h"

namespace mtensor {

ModelInputItem::ModelInputItem(Tensor input_ids, std::size_t kv_len, std::vector<float*> block_addresses,
                               bool is_decode, std::optional<std::size_t> req_id, bool need_sample)
    : input_ids_(std::move(input_ids)), kv_len_(kv_len), is_decode_(is_decode),
      block_addresses_(std::move(block_addresses)), req_id_(req_id), need_sample_(need_sample) {
    if (input_ids_.empty() || input_ids_.dim() != 1 || input_ids_.dtype() != Dtype::kInt32) {
        throw std::invalid_argument("ModelInputItem requires a nonempty Int32 token vector");
    }
}

ModelInput::ModelInput(std::vector<ModelInputItem> batches)
    : batches_(std::move(batches)), cu_seqlens_q_{0} {
    for (const auto& item : batches_) {
        const int tokens = item.input_ids().size(0);
        const auto start = cu_seqlens_q_.back();
        if (tokens > std::numeric_limits<int>::max() - start ||
            item.kv_len() > static_cast<std::size_t>(std::numeric_limits<int>::max() - tokens)) {
            throw std::out_of_range("Model input exceeds the supported token range");
        }
        cu_seqlens_q_.push_back(start + tokens);

        const auto block_start = block_addresses_.size();
        const auto& addresses = item.block_addresses();
        block_addresses_.insert(block_addresses_.end(), addresses.begin(), addresses.end());
        for (int row = 0; row < tokens; ++row) {
            block_queries_.push_back({block_start, item.kv_len() + static_cast<std::size_t>(row)});
        }
    }
}

Tensor ModelInput::pack_ids(Device device, std::size_t context_length) const {
    if (batches_.empty()) throw std::invalid_argument("Model input requires at least one input sequence");
    Tensor ids({cu_seqlens_q_.back()}, Dtype::kInt32, device);
    for (std::size_t i = 0; i < batches_.size(); ++i) {
        const auto& batch = batches_[i];
        if (batch.kv_len() + batch.num_input_tokens() > context_length) {
            throw std::invalid_argument("Model input sequence exceeds context_length");
        }
        ids.narrow(0, cu_seqlens_q_[i], cu_seqlens_q_[i + 1] - cu_seqlens_q_[i]).copy_(batch.input_ids());
    }
    return ids;
}

} // namespace mtensor
