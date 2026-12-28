#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "inference/block_manager.h"
#include "mini_infer/inference/request_result.h"

namespace mtensor {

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

    bool is_prefill() const noexcept {
        return num_computed_tokens_ < prompt_len_ ||
               // 抢占恢复时，即使 prompt 已算完，仍可能有多个已生成的 token 需要重算 KV。
               token_ids_.size() - num_computed_tokens_ > 1;
    }

    // 从 start 复制 count 个 token 到 CPU 缓冲区，返回下一个写入位置。
    // 本轮起点可跳过同批共享前缀，但前向成功前不推进计算进度。
    std::int32_t* copy_input_tokens(std::int32_t* dst, std::size_t start, std::size_t count) const;
    void reset_computed_tokens() noexcept { num_computed_tokens_ = 0; }
    void append_token(std::int32_t token_id);

private:
    friend class CacheManager;
    friend class Scheduler;

    inline static RequestId next_id_ = 0;
    RequestId req_id_;
    RequestStatus status_ = RequestStatus::kWaiting;
    bool reported_prompt_cache_ = false; // 抢占会重置计算进度，但不能重复上报首次命中数。
    std::size_t max_new_token_;
    std::vector<std::int32_t> token_ids_;
    std::vector<BlockId> block_ids_; // 按 token 顺序记录请求实际持有的 KV 块号。
    std::vector<BlockHash> block_hashes_; // token 只追加，抢占后仍可复用满块哈希链。
    std::size_t prompt_len_;
    std::size_t num_computed_tokens_ = 0;
#ifdef ENABLE_METRICS
    std::chrono::steady_clock::time_point last_token_time_; // 首个 token 生成前保存调度入队时间。
#endif
};

} // namespace mtensor
