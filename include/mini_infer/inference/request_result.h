#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace mtensor {

using RequestId = std::size_t;

enum class RequestStatus { kWaiting, kRunning, kSuccess, kError, kCancelled };

struct RequestResult {
    std::optional<RequestId> req_id; // 提交被拒绝时没有 ID。
    RequestStatus status;
    std::optional<std::int32_t> token_id; // 仅在本轮采出了 token 时有值。
    std::string error_message;

    static RequestResult error(std::string reason, std::optional<RequestId> id = std::nullopt);
};

} // namespace mtensor
