#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mtensor {

using RequestId = std::size_t;

enum class RequestStatus { kWaiting,
                           kRunning,
                           kSuccess,
                           kError,
                           kCancelled };

struct RequestResult {
    std::optional<RequestId> req_id; // 提交被拒绝时没有 ID。
    RequestStatus status;
    std::optional<std::int32_t> token_id; // 本轮回流的 token；用于判停的 EOS 不回流。
    std::string error_message;
    // 只在首次 Prefill 的结果上返回；0 表示未命中，抢占恢复不重复计算。
    std::optional<std::size_t> cached_prompt_tokens = std::nullopt;

    bool is_finished() const noexcept {
        return status == RequestStatus::kSuccess || status == RequestStatus::kError || status == RequestStatus::kCancelled;
    }

    static RequestResult error(std::string reason, std::optional<RequestId> id = std::nullopt);
};

struct GenerationResult {
    RequestId req_id;
    RequestStatus status;
    std::vector<std::int32_t> token_ids;
    std::string error_message;
};

} // namespace mtensor
