#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "inference/block_manager.h"
#include "mini_infer/core/tensor/layout_view.h"
#include "mini_infer/core/tensor/tensor.h"

namespace mtensor {

using RequestId = std::size_t;

class Request {
public:
    explicit Request(std::vector<std::int32_t> prompt, std::size_t max_new_token = 0);

    RequestId req_id() const noexcept { return req_id_; }
    std::size_t max_new_token() const noexcept { return max_new_token_; }
    const std::vector<std::int32_t>& token_ids() const noexcept { return token_ids_; }
    std::size_t prompt_len() const noexcept { return prompt_len_; }
    std::size_t num_generated_tokens() const noexcept { return token_ids_.size() - prompt_len_; }
    std::size_t num_computed_tokens() const noexcept { return num_computed_tokens_; }
    std::size_t num_blocks() const noexcept { return block_ids_.size(); }
    const std::vector<BlockId>& block_ids() const noexcept { return block_ids_; }

    // 将本轮 token 复制到指定设备上的一维 Int32 Tensor；count 为 0 时返回空 Tensor。
    Tensor next_input_tokens(std::size_t count, Device device = Device::kCPU) const;
    // sample 结束后标记
    void mark_tokens_computed(std::size_t count);
    void reset_computed_tokens() noexcept { num_computed_tokens_ = 0; }
    void append_token(std::int32_t token_id);
    // 批量追加外部结果；token_ids 不得引用本请求的 token 历史。
    void append_tokens(LayoutView<std::int32_t> token_ids);

private:
    friend class CacheManager;

    inline static RequestId next_id_ = 0;
    RequestId req_id_;
    std::size_t max_new_token_;
    std::vector<std::int32_t> token_ids_;
    std::vector<BlockId> block_ids_; // 按 token 顺序记录请求实际持有的 KV 块号。
    std::size_t prompt_len_;
    std::size_t num_computed_tokens_ = 0;
};

} // namespace mtensor
