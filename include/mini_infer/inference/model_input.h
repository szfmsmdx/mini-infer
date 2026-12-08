#pragma once

#include <cstddef>
#include <vector>

#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

class ModelInputItem {
public:
    // 按 token 顺序借用当前模型的 KV 块，直到 forward 完成。
    ModelInputItem(Tensor input_ids, std::size_t kv_len, std::vector<float*> block_addresses,
                   bool is_decode);

    const Tensor& input_ids() const noexcept { return input_ids_; }
    std::size_t num_input_tokens() const noexcept { return input_ids_.numel(); }
    std::size_t kv_len() const noexcept { return kv_len_; }
    const std::vector<float*>& block_addresses() const noexcept { return block_addresses_; }
    bool is_decode() const noexcept { return is_decode_; }
    bool is_prefill() const noexcept { return !is_decode_; }

private:
    Tensor input_ids_;
    std::size_t kv_len_;
    bool is_decode_;
    std::vector<float*> block_addresses_;
};

class ModelInput {
public:
    explicit ModelInput(std::vector<ModelInputItem> batches);

    const std::vector<ModelInputItem>& batches() const noexcept { return batches_; }
    // 分页批次的输入 token 累积偏移：[0, len_0, len_0+len_1, ...]。
    const std::vector<int>& cu_seqlens_q() const noexcept { return cu_seqlens_q_; }

private:
    std::vector<ModelInputItem> batches_;
    std::vector<int> cu_seqlens_q_;
};

} // namespace mtensor
