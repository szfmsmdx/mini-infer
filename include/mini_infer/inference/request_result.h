#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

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

    bool is_finished() const noexcept {
        return status == RequestStatus::kSuccess || status == RequestStatus::kError || status == RequestStatus::kCancelled;
    }

    static RequestResult error(std::string reason, std::optional<RequestId> id = std::nullopt);
};

} // namespace mtensor
